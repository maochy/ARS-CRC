import numpy as np

def cosine_matrix(vectors):
    vectors = np.asarray(vectors, dtype=np.float64)
    length = np.linalg.norm(vectors, axis=1, keepdims=True)
    unit = vectors / np.where(length > 0, length, 1)
    value = np.clip(unit @ unit.T, -1, 1)
    np.fill_diagonal(value, 1)
    return value

def pearson_matrix(vectors):
    vectors = np.asarray(vectors, dtype=np.float64)
    return cosine_matrix(vectors - vectors.mean(axis=1, keepdims=True))

def _masked_mean(states, mask):
    weights = mask.unsqueeze(-1).to(states.dtype)
    return (states * weights).sum(1) / weights.sum(1).clamp(min=1)

def encode(codes, family, settings, model_path=None, device=None, batch_size=None, offline=False):
    import torch
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer, RobertaConfig, RobertaModel, RobertaTokenizer

    identified = {"CodeGPT": settings.codegpt_model, "CodeBERT": settings.codebert_model,
                  "GraphCodeBERT": settings.graphcodebert_model, "UniXcoder": settings.unixcoder_model}
    checkpoint = model_path or identified[family]
    location = device or ("cuda" if torch.cuda.is_available() else "cpu")
    options = {"local_files_only": offline}
    if batch_size is None:
        batch_size = {"CodeGPT": 32, "CodeBERT": 16, "GraphCodeBERT": 16, "UniXcoder": 64}[family]
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    if family == "UniXcoder":
        tokenizer = RobertaTokenizer.from_pretrained(checkpoint, **options)
        config = RobertaConfig.from_pretrained(checkpoint, **options)
        config.is_decoder = True
        model = RobertaModel.from_pretrained(checkpoint, config=config, **options)
        tokenizer.add_tokens(["<mask0>", "<encoder-only>", "<decoder-only>", "<encoder-decoder>"], special_tokens=True)
        if len(tokenizer) > model.get_input_embeddings().num_embeddings:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(settings.cluster_seed)
                model.resize_token_embeddings(len(tokenizer))
    else:
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, **options)
        if tokenizer.pad_token_id is None:
            if tokenizer.eos_token_id is None:
                raise ValueError(f"{checkpoint}: tokenizer needs a pad or EOS token")
            tokenizer.pad_token = tokenizer.eos_token
        model_type = AutoModelForCausalLM if family == "CodeGPT" else AutoModel
        model = model_type.from_pretrained(checkpoint, **options)
    model.to(location).eval()
    batches = []
    with torch.no_grad():
        for offset in range(0, len(codes), batch_size):
            texts = codes[offset:offset + batch_size]
            if family == "UniXcoder":
                ids = []
                for text in texts:
                    body = tokenizer.tokenize(text)[:settings.max_tokens - 4]
                    tokens = [tokenizer.cls_token, "<encoder-only>", tokenizer.sep_token, *body, tokenizer.sep_token]
                    encoded = tokenizer.convert_tokens_to_ids(tokens)
                    ids.append(encoded + [tokenizer.pad_token_id] * (settings.max_tokens - len(encoded)))
                inputs = torch.tensor(ids, device=location)
                mask = inputs.ne(tokenizer.pad_token_id)
                states = model(inputs, attention_mask=mask.unsqueeze(1) & mask.unsqueeze(2), use_cache=False)[0]
                pooled = _masked_mean(states, mask)
            else:
                batch = tokenizer(texts, padding=True, truncation=True, max_length=settings.max_tokens,
                                  return_tensors="pt").to(location)
                if family == "CodeGPT":
                    states = model(**batch, output_hidden_states=True, use_cache=False).hidden_states[-1]
                    pooled = _masked_mean(states, batch["attention_mask"])
                elif family == "GraphCodeBERT":
                    pooled = torch.stack([model(item[None, :])[0][0, 0] for item in batch["input_ids"]])
                else:
                    pooled = model(**batch).last_hidden_state[:, 0, :]
            batches.append(pooled.float().cpu().numpy())
    return np.concatenate(batches, axis=0)

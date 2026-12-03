# ARS-CRC: Adaptive Random Selection of JUnit Test Cases Based on Code Representation Learning and Spectral Clustering

**Overview**

In Java regression testing, similar JUnit test cases may detect the same faults. As test suites grow, test suite reduction aims to select a representative subset within the available testing budget while preserving fault detection capability. The semantics and syntactic structure of test code provide complementary information for measuring similarity between test cases.

ARS-CRC combines code representation learning with spectral clustering in a two-stage adaptive random selection procedure. In the first stage, Pearson correlations between embeddings from a pretrained CodeGPT model guide spectral clustering and the selection of an intermediate subset. In the second stage, cosine similarities between TreeCen features extracted from abstract syntax trees guide a new clustering of the intermediate subset and the selection of a final subset that meets the test budget. Both stages assign selection quotas based on cluster size. Selection within each cluster starts at its medoid and uses the max-min distance criterion to fill the remaining quota.

**Project Layout**

- Spectral clustering, adaptive random selection, the two-stage selection procedure, and TreeCen feature extraction. [src/ars_crc/main_algorithm/](src/ars_crc/main_algorithm/)
- Test code encoding and similarity computation. [src/ars_crc/representations.py](src/ars_crc/representations.py)
- Baseline implementations. [src/ars_crc/baselines/](src/ars_crc/baselines/)
- Experiment parameters and model configuration. [src/ars_crc/configs/paper.json](src/ars_crc/configs/paper.json)
- Test method CSV files for the 16 experimental subjects. [data/test_suites/](data/test_suites/)
- Experiment results are stored in `results/`.

**Supported Algorithms**

- RT
- LD-ART
- NCD-ART
- Jaccard-ART
- ASTLD-ART
- ATM-Combined
- ATM-TreeEdit
- LTM-CodeBERT
- LTM-GraphCodeBERT
- LTM-UniXcoder
- LTM-CodeGPT
- ARS-CRC

**Usage**

From the project root, install the dependencies using Python 3.10 or 3.11.

```sh
python -m pip install ".[ga,jaccard,models]"
```

Each run processes one project version. Provide a UTF-8 CSV file with a unique test case identifier in the `test_case` column and the corresponding Java test method source code in the `test_code` column. The following command performs one trial at a 50% test budget and saves the selected test identifiers to `selections.json`.

```sh
python -m ars_crc run --method ARS-CRC --cases data/test_suites/JacksonXml/6.csv --budget 50 --runs 1 --output selections.json
```

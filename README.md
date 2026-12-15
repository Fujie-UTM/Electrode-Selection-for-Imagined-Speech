# Cross-participant electrode selection for electroencephalography-based imagined speech decoding using mutual information and global redundancy minimisation

## 1. Datasets

The datasets used in this study can be downloaded from the following official sources:

- **2020 International BCI Competition (Track 3) dataset (IBCIC2020):**  
  [Download dataset](https://osf.io/pq7vb/overview)

- **KaraOne dataset (University of Toronto):**  
  [Download dataset](https://www.cs.toronto.edu/~complingweb/data/karaOne/karaOne.html)

## 2. Project Overview

Please use the project functionality in the Spyder IDE to open and run the corresponding project.

This repository contains two projects:

| Project | Dataset |
| --- | --- |
| `electrode selection IBCIC2020` | 2020 International BCI Competition (Track 3) |
| `electrode selection KaraOne` | KaraOne |

## 3. Processing Workflow

Each project consists of four main steps:

1. **EEG Signal Preprocessing**  
   Preprocess the raw EEG signals.

2. **Cross-participant Electrode Ranking**  
   Perform cross-participant electrode ranking.

3. **Within-participant Classification and Statistical Analysis**  
   Perform within-participant cross-validation using a random forest classifier based on the electrode rankings obtained in Step 2 and random electrode selection, followed by statistical analysis.

4. **Results Visualisation**  
   Generate figures to visualise the experimental results.

## 4. Dataset Preparation

Download and extract the original datasets. Place the raw EEG data files in the following directory of each corresponding project:

`<project_root>/data/0_raw_data/`

### 4.1. IBCIC2020 Dataset

Place the EEG data files (`.mat`) in the following three subfolders:

- `Training set/`
- `Validation set/`
- `Test set/`

Ensure that the `Test set/` folder also contains the following file:

`Track3_Answer Sheet_Test.xlsx`

### 4.2. KaraOne Dataset

Place the EEG data files (`*Data.cnt`) in the corresponding participant-specific subfolders under `Kara One with correct labels/`.

Ensure that each participant's subfolder contains both the EEG data file and the corresponding label file (`*_p.txt`) with the matching participant code.

**Important:** Please use the label files provided in this repository instead of the original label files downloaded from the official dataset website.

### 4.3. KaraOne Label Corrections

The following original label files contained errors. I reviewed the corresponding audio files, removed duplicate labels, and corrected the errors.

- `MM08_p.txt`
- `MM10_p.txt`
- `MM11_p.txt`
- `MM14_p.txt`
- `MM15_p.txt`
- `MM18_p.txt`
- `MM19_p.txt`
- `MM21_p.txt`

For further details regarding these corrections, please refer to `label correction table.xlsx`.

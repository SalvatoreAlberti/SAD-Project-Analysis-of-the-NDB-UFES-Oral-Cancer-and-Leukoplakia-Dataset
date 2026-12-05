# Oral Cancer & Leukoplakia Analysis (NDB-UFES)

Statistical analysis of the NDB-UFES dataset, which combines histopathological images and patient data on oral cancer and leukoplakia.

## What the project does

1. **Image processing:** extracts the hematoxylin channel from each image to highlight nuclei.
2. **Nuclei count:** runs a Roboflow detection workflow and adds the number of nuclei to the dataset.
3. **Data preparation and EDA:** univariate and bivariate analysis, kNN imputation of missing values.
4. **Research questions:**
   - **RQ1:** hierarchical clustering on lesion size (`larger_size`) and number of nuclei, with silhouette analysis.
   - **RQ2:** association between the clusters and clinical/demographic variables (chi-squared and Fisher tests, Cramér's V).
   - **RQ3:** relationship between the clusters and clinical risk (leukoplakia without dysplasia, with dysplasia, OSCC).
5. **Privacy experiment:** logistic regression inference with sensitive features (age group, skin color, gender) encrypted using CKKS homomorphic encryption (TenSEAL).

## Structure

- `scripts/`: Python scripts for images, dataset and encryption
- `R/EDA/`: exploratory data analysis and imputation
- `R/RQ/`: one folder per research question

## How to run

The dataset is not included. Download NDB-UFES and place it in a `dataset/` folder **next to** the repository folder.

```bash
pip install -r scripts/requirements.txt
python scripts/trasformazione_immagini.py
python scripts/Estrazione_nucleo.py   # requires your own Roboflow API key and workflow
```

Move the generated `dataset_nuclei.csv` to `dataset/dataset_modificato.csv`, then run `python scripts/dataset_modificato.py` and the R scripts (EDA first, then RQ1 to RQ3). Update the `setwd()` paths in the R scripts before running them.

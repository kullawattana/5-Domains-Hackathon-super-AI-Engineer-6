# Super AI Engineer Season 6 - 5 Domains Hackathon

This repository contains notebook solutions for the Super AI Engineer Season 6 individual hackathon. The work is organized into five machine learning domains, each focused on a different data modality and prediction task.

The notebooks are designed to be run in Kaggle or Google Colab. Most datasets are downloaded from Kaggle competitions or referenced from Kaggle input directories, and each notebook prepares a `submission.csv` file for the corresponding task.

## Project Structure

```text
.
├── Week-4 Domain 1/
│   └── House-Recognition.ipynb
├── Week-4 Domain 2/
│   └── Word-Segmentation.ipynb
├── Week-4 Domain 3/
│   └── Sleep-Stage-Classification.ipynb
├── Week-4 Domain 4/
│   └── Heart-Disease-Prediction.ipynb
├── Week-4 Domain 5/
│   └── Thai-Language-Image-Captioning.ipynb
└── [SS6] 5 Domains Hackathon.pdf
```

## Domains

### Domain 1: House Recognition

Image classification notebook for recognizing house categories from competition images.

Main workflow:

- Download the Kaggle competition dataset.
- Prepare image datasets and transforms.
- Train a PyTorch image model using `timm`.
- Run inference on the test set.
- Generate a submission file.

Key tools: PyTorch, timm, PIL, pandas, NumPy.

### Domain 2: Word Segmentation

Thai word segmentation notebook using character-level labels.

Main workflow:

- Load Thai test text and sample submission data.
- Build utility functions for character-level BIOE word labels.
- Prepare silver-standard training data using Thai tokenizers and external corpora.
- Fine-tune WangchanBERTa for token classification.
- Convert model predictions into the required submission format.
- Validate the generated submission file.

Key tools: PyThaiNLP, attacut, Hugging Face Transformers, PyTorch, datasets.

### Domain 3: Sleep Stage Classification

Time-series classification notebook for predicting sleep stages from wearable biosignals.

Target classes:

- `W` - Wake
- `N1`
- `N2`
- `N3`
- `R` - REM

Main workflow:

- Download and unzip the Kaggle competition dataset.
- Segment biosignal data into fixed-size windows.
- Extract statistical and spectral features from BVP, accelerometer, temperature, EDA, HR, and IBI signals.
- Train a 5-fold LightGBM ensemble with class weighting.
- Evaluate out-of-fold performance.
- Predict test segments and generate `submission.csv`.

Key tools: pandas, NumPy, SciPy, LightGBM, scikit-learn.

### Domain 4: Heart Disease Prediction

Tabular classification notebook for predicting whether a patient has a history of heart disease or heart attack.

Main workflow:

- Load training and test CSV files.
- Clean categorical and numerical features.
- Apply feature encoding, imputation, and scaling.
- Handle class imbalance with SMOTE.
- Train a logistic regression model.
- Generate a Kaggle submission file.

Key tools: pandas, NumPy, scikit-learn, imbalanced-learn, seaborn, matplotlib.

### Domain 5: Thai Language Image Captioning

Image captioning notebook that generates Thai captions for test images.

Main workflow:

- Install model and translation dependencies.
- Load a vision-language captioning model.
- Generate English captions from images.
- Translate generated captions into Thai.
- Save image IDs and Thai captions to `submission.csv`.

Key tools: Hugging Face Transformers, BLIP-2, PyTorch, PyThaiNLP, fairseq, PIL.

## Requirements

The exact dependencies vary by notebook. Common packages include:

- Python 3.10+
- pandas
- NumPy
- scikit-learn
- PyTorch
- Hugging Face Transformers
- Kaggle API
- tqdm
- matplotlib
- seaborn

Additional task-specific packages are installed directly inside each notebook, such as `timm`, `pythainlp`, `attacut`, `lightgbm`, `fairseq`, `bitsandbytes`, and `imbalanced-learn`.

## Running the Notebooks

1. Open the target notebook in Kaggle or Google Colab.
2. If the notebook uses Kaggle downloads, upload a valid `kaggle.json` API token when required.
3. Run the installation and dataset download cells.
4. Execute the notebook cells in order.
5. Check the generated `submission.csv` file.
6. Submit the file to the corresponding Kaggle competition.

## Notes

- Large datasets and generated model artifacts are not included in this repository.
- Some notebooks assume Kaggle paths such as `/kaggle/input/...` or Colab paths such as `/content`.
- GPU runtime is recommended for the image recognition, word segmentation, sleep stage, and image captioning notebooks.
- The hackathon brief is included in `[SS6] 5 Domains Hackathon.pdf`.

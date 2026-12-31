# SMS Spam Detector

A beginner machine learning project that predicts whether an SMS message is **spam** or **not spam**.

## How it works

The project uses TF-IDF to turn message text into numbers, then a Multinomial Naive Bayes model predicts the label. A small Streamlit app lets you enter a message and see the prediction.

## Technologies

- Python
- pandas
- scikit-learn
- Streamlit
- joblib

## Project files

```text
spam-detector/
├── app.py                  # Streamlit app
├── data/
│   └── spam.csv            # Labeled SMS dataset
├── models/
│   └── spam_model.joblib   # Saved model pipeline
├── src/
│   └── train.py            # Script to train and evaluate the model
├── requirements.txt
└── README.md
```

## Run the project

Create and activate a virtual environment, then install the packages:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Train the model:

```bash
python src/train.py
```

This prints evaluation results and saves the trained pipeline in `models/spam_model.joblib`.

Start the app:

```bash
streamlit run app.py
```

Open the local address shown in the terminal, usually `http://localhost:8501`.

## Model results

On one 80/20 train/test split, the model achieved **96% accuracy**. It detected 105 of 149 spam messages in the test set, so some spam messages were missed. Results may differ if the dataset or split changes.

## Dataset

The SMS Spam Collection dataset was downloaded from [Kaggle](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset). The original dataset is available from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/228/sms+spam+collection).

## Note

This is a beginner learning project. The model can make mistakes, and the dataset may not represent all current spam messages or languages.
import numpy as np
import pandas as pd
from datasets import Dataset, DatasetDict
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoTokenizer, TrainingArguments


def make_dataset(csv_path: str, test_size: float, seed: int) -> DatasetDict:
    # قراءة الـ CSV
    df = pd.read_csv(csv_path)
    
    # تحويل لـ Hugging Face Dataset
    ds = Dataset.from_pandas(df, preserve_index=False)
    
    # تقسيم train/test
    split = ds.train_test_split(test_size=test_size, seed=seed)
    
    return split


def tokenize_dataset(ds_dict: DatasetDict, tokenizer_name: str, max_length: int) -> DatasetDict:
    # تحميل الـ tokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    
    # دالة التحويل
    def tokenize_fn(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length,
        )
    
    # تطبيق على كل الـ splits
    tokenized = ds_dict.map(tokenize_fn, batched=True)
    
    return tokenized


def make_training_args(
    output_dir: str,
    lr: float,
    epochs: int,
    batch_size: int,
    seed: int,
) -> TrainingArguments:
    return TrainingArguments(
        output_dir=output_dir,
        learning_rate=lr,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        seed=seed,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=50,
    )


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    
    # أخذ أعلى قيمة من الـ logits
    preds = np.argmax(logits, axis=1)
    
    accuracy = accuracy_score(labels, preds)
    macro_f1 = f1_score(labels, preds, average="macro")
    
    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
    }
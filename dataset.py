import torch
from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import AutoTokenizer

def load_data(dataset_name="snli", batch_size=32, max_length=128):
    """
    Charge un dataset parmi 'snli', 'imdb', 'ag_news', 'yelp_review_full', 'dbpedia_14'
    et prépare les dataloaders PyTorch.
    On utilise le tokenizer bert-base-uncased.
    """
    print(f"Chargement du dataset {dataset_name}...")
    dataset = load_dataset(dataset_name)

    print("Chargement du tokenizer bert-base-uncased...")
    tokenizer = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased")
    
    # Paramètres spécifiques aux datasets
    if dataset_name == "snli":
        dataset = dataset.filter(lambda example: example['label'] != -1)
        num_classes = 3
        def tokenize_function(examples):
            return tokenizer(examples["premise"], examples["hypothesis"], 
                             padding="max_length", truncation=True, max_length=max_length)
    else:
        # Pour les datasets avec un seul texte en entrée
        if dataset_name == "imdb":
            text_col, num_classes = "text", 2
        elif dataset_name == "ag_news":
            text_col, num_classes = "text", 4
        elif dataset_name == "yelp_review_full":
            text_col, num_classes = "text", 5
        elif dataset_name == "dbpedia_14":
            text_col, num_classes = "content", 14
        else:
            raise ValueError("Dataset non supporté")

        def tokenize_function(examples):
            return tokenizer(examples[text_col], padding="max_length", truncation=True, max_length=max_length)

    print("Tokenisation en cours...")
    tokenized_datasets = dataset.map(tokenize_function, batched=True)

    # Convertir en tenseurs PyTorch et sélectionner les colonnes utiles
    tokenized_datasets.set_format(type='torch', columns=['input_ids', 'attention_mask', 'label'])

    train_dataloader = DataLoader(tokenized_datasets["train"], shuffle=True, batch_size=batch_size)
    
    # Certains datasets ont 'test', d'autres utilisent 'validation'
    if "validation" in tokenized_datasets:
        val_dataloader = DataLoader(tokenized_datasets["validation"], batch_size=batch_size)
    else:
        # Si pas de validation, on utilise un petit subset du train par ex (ou ici juste le test)
        val_dataloader = DataLoader(tokenized_datasets["test"], batch_size=batch_size)
        
    if "test" in tokenized_datasets:
        test_dataloader = DataLoader(tokenized_datasets["test"], batch_size=batch_size)
    else:
        test_dataloader = val_dataloader

    return train_dataloader, val_dataloader, test_dataloader, tokenizer.vocab_size, num_classes

if __name__ == "__main__":
    train_dl, val_dl, test_dl, vocab_size, num_classes = load_data("snli", batch_size=16, max_length=64)
    print(f"Taille du vocabulaire : {vocab_size}, Classes: {num_classes}")
    batch = next(iter(train_dl))
    print("Dimensions d'un batch :")
    print(f"input_ids: {batch['input_ids'].shape}")
    print(f"attention_mask: {batch['attention_mask'].shape}")
    print(f"label: {batch['label'].shape}")

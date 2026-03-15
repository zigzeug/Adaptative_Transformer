import argparse
import json
import os
import torch
import torch.nn as nn
from torch.optim import AdamW
from transformers import get_scheduler
from tqdm import tqdm

from dataset import load_data
from models import BaselineTransformerClassifier, AdaptiveTransformerClassifier
from metrics import compute_metrics

def compute_adaptive_loss(task_loss, all_s, all_p, alpha,
                          s_target=None, s_min=None, s_max=None,
                          entropy_weight=0.0, use_normalized=False, baseline_loss=1.0):
    """
    Calcul de la pénalité adaptative sur le ratio de têtes s.
    
    Cas 1 (s_target défini) : pénalité envers une cible fixe
    Cas 2 (s_min/s_max définis) : pénalise seulement hors de [s_min, s_max]
    + optionnel : entropie sur p pour diversifier la sélection des têtes
    """
    import torch
    penalty = torch.tensor(0.0, device=task_loss.device)
    
    for s in all_s:
        s_mean = s.mean()
        if s_target is not None:
            penalty = penalty + (s_mean - s_target) ** 2
        elif s_min is not None and s_max is not None:
            if s_mean < s_min:
                penalty = penalty + (s_mean - s_min) ** 2
            elif s_mean > s_max:
                penalty = penalty + (s_mean - s_max) ** 2
    
    entropy_loss = torch.tensor(0.0, device=task_loss.device)
    if entropy_weight > 0:
        for p in all_p:
            entropy_loss = entropy_loss - entropy_weight * (p * torch.log(p + 1e-8)).sum(dim=-1).mean()
    
    if use_normalized:
        reg_loss = penalty * baseline_loss
        total_loss = (1 - alpha) * task_loss + alpha * reg_loss + entropy_loss
    else:
        reg_loss = alpha * penalty
        total_loss = task_loss + reg_loss + entropy_loss
    
    return total_loss, reg_loss.item(), entropy_loss.item()


def train_epoch(model, dataloader, optimizer, scheduler, device, alpha=0.01, 
                is_adaptive=False, ratio_override=None,
                s_target=None, s_min=None, s_max=None, entropy_weight=0.0,
                use_normalized=False, baseline_loss=1.0):
    model.train()
    total_loss = 0
    total_task_loss = 0
    total_reg_loss = 0
    total_s = 0

    criterion = nn.CrossEntropyLoss()

    progress_bar = tqdm(dataloader, desc="Training", leave=False)
    
    for batch in progress_bar:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)

        optimizer.zero_grad()

        logits, all_s, all_p = model(input_ids, attention_mask=attention_mask, ratio_override=ratio_override)
        task_loss = criterion(logits, labels)

        if is_adaptive:
            loss, reg_val, ent_val = compute_adaptive_loss(
                task_loss, all_s, all_p, alpha=alpha,
                s_target=s_target, s_min=s_min, s_max=s_max,
                entropy_weight=entropy_weight,
                use_normalized=use_normalized, baseline_loss=baseline_loss
            )
            s_avg = sum(s.mean().item() for s in all_s) / len(all_s)
            total_s += s_avg
        else:
            loss = task_loss
            reg_val = 0.0
            s_avg = 1.0

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        total_task_loss += task_loss.item()
        total_reg_loss += reg_val

        progress_bar.set_postfix({
            'loss': loss.item(),
            'task': task_loss.item(),
            's': s_avg
        })

    # Print selected experts per layer
    if is_adaptive and hasattr(model, 'blocks'):
        experts_dict = {}
        for i, block in enumerate(model.blocks):
            experts_dict[f"layer_{i}"] = block.attn.last_selected
        print(f"Selected experts per layer: {experts_dict}")

    steps = len(dataloader)
    return {
        "loss": total_loss / steps,
        "task_loss": total_task_loss / steps,
        "reg_loss": total_reg_loss / steps if is_adaptive else 0,
        "s_avg": total_s / steps if is_adaptive else 1.0
    }

def eval_model(model, dataloader, device):
    model.eval()
    all_logits = []
    all_labels = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating", leave=False):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            logits, _, _ = model(input_ids, attention_mask=attention_mask)
            all_logits.append(logits)
            all_labels.append(labels)

    all_logits = torch.cat(all_logits, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    
    metrics = compute_metrics(all_logits, all_labels)
    return metrics

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        device = torch.device("mps")
    print(f"Using device: {device}")

    # Load data
    train_dl, val_dl, test_dl, vocab_size, num_classes = load_data(
        dataset_name=args.dataset, batch_size=args.batch_size, max_length=args.max_length
    )

    # Init model
    if args.model_type == "baseline":
        model = BaselineTransformerClassifier(
            vocab_size=vocab_size, num_classes=num_classes, 
            d_model=args.d_model, num_heads=args.num_heads, 
            num_layers=args.num_layers, max_len=args.max_length
        ).to(device)
        is_adaptive = False
    elif args.model_type == "adaptive":
        model = AdaptiveTransformerClassifier(
            vocab_size=vocab_size, num_classes=num_classes,
            d_model=args.d_model, num_heads=args.num_heads,
            num_blocks=args.num_layers, alpha=args.alpha, max_len=args.max_length
        ).to(device)
        is_adaptive = True
    else:
        raise ValueError("Invalid model type")

    print(f"Model initialized: {args.model_type} with {sum(p.numel() for p in model.parameters())} parameters.")

    # Optimizer
    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    num_training_steps = args.epochs * len(train_dl)
    scheduler = get_scheduler("linear", optimizer=optimizer, num_warmup_steps=int(0.1*num_training_steps), num_training_steps=num_training_steps)

    results = []
    start_epoch = 0
    
    # Generate dynamic descriptive checkpoint name
    if is_adaptive:
        if args.s_target is not None:
            config_str = f"cas1_s0{args.s_target}"
        elif args.s_min is not None and args.s_max is not None:
            config_str = f"cas2_range_{args.s_min}_{args.s_max}"
        else:
            config_str = "adaptive_default"
            
        if args.use_normalized:
            config_str += f"_new_alpha{args.alpha}"
        else:
            config_str += f"_old_alpha{args.alpha}"
            
        if args.delay_adaptive:
            config_str += "_delay"
            
        ckpt_name = f"checkpoint_{args.dataset}_{config_str}.pt"
    else:
        ckpt_name = f"checkpoint_{args.dataset}_baseline.pt"

    # Save directory (Google Drive on Colab to persist between sessions)
    os.makedirs(args.save_dir, exist_ok=True)
    checkpoint_path = os.path.join(args.save_dir, ckpt_name)

    # Resume from checkpoint if available
    if os.path.exists(checkpoint_path):
        print(f"\nCheckpoint trouvé : {checkpoint_path}. Reprise de l'entraînement...")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = checkpoint["epoch"]  # epoch suivante à entraîner
        results = checkpoint.get("results", [])
        print(f"Reprise à partir de l'epoch {start_epoch + 1}/{args.epochs}")

    # Training loop
    try:
        for epoch in range(start_epoch, args.epochs):
            print(f"\n--- Epoch {epoch+1}/{args.epochs} ---")
            
            # Delay adaptive schedule logic
            current_is_adaptive = is_adaptive
            current_ratio = None
            if is_adaptive and args.delay_adaptive:
                if epoch < 5:
                    current_is_adaptive = False
                    current_ratio = 1.0
                    print("Delay Adaptive: Using all heads (ratio_override=1.0) for this epoch.")
                else:
                    print("Delay Adaptive: Switching to adaptive head selection!")

            train_metrics = train_epoch(model, train_dl, optimizer, scheduler, device, alpha=args.alpha, is_adaptive=current_is_adaptive, ratio_override=current_ratio, s_target=args.s_target, s_min=args.s_min, s_max=args.s_max, entropy_weight=args.entropy_weight, use_normalized=args.use_normalized, baseline_loss=args.baseline_loss)
            val_metrics = eval_model(model, val_dl, device)
            
            print(f"Train - Loss: {train_metrics['loss']:.4f} | Task Loss: {train_metrics['task_loss']:.4f} | s_avg: {train_metrics['s_avg']:.3f}")
            print(f"Val   - Acc: {val_metrics['accuracy']:.4f} | F1: {val_metrics['f1']:.4f} | AUC: {val_metrics['auc']:.4f}")
            
            results.append({
                "epoch": epoch + 1,
                "train": train_metrics,
                "val": val_metrics
            })

            # Save checkpoint after each epoch
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "results": results,
            }, checkpoint_path)
            print(f"Checkpoint sauvegardé : {checkpoint_path} (epoch {epoch+1})")

    except KeyboardInterrupt:
        print("\nTraining interrupted by user. Evaluating on test set...")

    # Test
    print("\n--- Evaluating on Test Set ---")
    test_metrics = eval_model(model, test_dl, device)
    print(f"Test  - Acc: {test_metrics['accuracy']:.4f} | F1: {test_metrics['f1']:.4f} | AUC: {test_metrics['auc']:.4f}")

    # Save results
    output_filename = os.path.join(args.save_dir, f"results_{args.dataset}_{args.model_type}.json")
    print(f"\nSaving results to {output_filename}")
    with open(output_filename, "w") as f:
        json.dump({"test": test_metrics, "history": results}, f, indent=4)
        
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_type", type=str, choices=["baseline", "adaptive"], required=True, 
                        help="Choose 'baseline' or 'adaptive'")
    parser.add_argument("--dataset", type=str, default="snli",
                        choices=["snli", "imdb", "ag_news", "yelp_review_full", "dbpedia_14"])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--num_layers", type=int, default=3)
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument("--s_target", type=float, default=None, help="Target ratio s₀ (Cas 1: quadratic penalty towards target)")
    parser.add_argument("--s_min", type=float, default=None, help="Min ratio (Cas 2: no penalty in [s_min, s_max])")
    parser.add_argument("--s_max", type=float, default=None, help="Max ratio (Cas 2: no penalty in [s_min, s_max])")
    parser.add_argument("--entropy_weight", type=float, default=0.0, help="Weight for entropy on head selection probabilities")
    parser.add_argument("--use_normalized", action="store_true", help="Use normalized interpolation formula: (1-alpha)*L_task + alpha*L_base*penalty")
    parser.add_argument("--baseline_loss", type=float, default=1.0, help="Average validation/train loss of baseline model for normalization")
    parser.add_argument("--delay_adaptive", action="store_true", help="Delay adaptive head selection until epoch 5")
    parser.add_argument("--save_dir", type=str, default="/content/drive/MyDrive/AdaptativeTransformer",
                        help="Dossier de sauvegarde des checkpoints et résultats (Google Drive par défaut)")
    
    args = parser.parse_args()
    main(args)

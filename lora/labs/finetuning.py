"""Adaptação real de um modelo causal pré-treinado com LoRA, em CPU.

O teste não participa do treinamento ou da escolha de checkpoint.
Dados fictícios e pequenos: o resultado é didático, não um benchmark.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import resource
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, PeftModel, get_peft_model

ROOT = Path(__file__).resolve().parents[1]
MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
CATEGORIES = ["REDE", "BANCO", "ACESSO"]
INSTRUCTION = (
    'Classifique o chamado de TI em REDE, BANCO ou ACESSO. '
    'Responda apenas com um JSON no formato {"categoria":"REDE"}, '
    'substituindo REDE pela categoria correta.'
)


def digest(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def read_partitions(path):
    raw = json.loads(path.read_text(encoding="utf-8"))
    partitions = {}
    seen = set()
    for split in ("train", "validation", "test"):
        rows = []
        for category, texts in raw[split].items():
            if category not in CATEGORIES:
                raise ValueError(f"Categoria inválida: {category}")
            for text in texts:
                key = text.strip().casefold()
                if key in seen:
                    raise ValueError(f"Frase duplicada entre partições: {text}")
                seen.add(key)
                rows.append({"texto": text, "categoria": category})
        partitions[split] = rows
    return partitions


def prompt_ids(tokenizer, text):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": INSTRUCTION + "\nChamado: " + text}],
        tokenize=True, add_generation_prompt=True,
    )


def completion(category):
    return json.dumps({"categoria": category}, ensure_ascii=False, separators=(",", ":"))


def encode(tokenizer, row):
    prompt = prompt_ids(tokenizer, row["texto"])
    answer = tokenizer.encode(completion(row["categoria"]), add_special_tokens=False)
    ids = prompt + answer + [tokenizer.eos_token_id]
    if len(ids) > 192:
        raise ValueError("Exemplo excede 192 tokens. Reduza o texto ou ajuste o limite conscientemente.")
    return {"input_ids": ids, "labels": [-100] * len(prompt) + answer + [tokenizer.eos_token_id]}


def collate(rows, pad_id):
    width = max(len(r["input_ids"]) for r in rows)
    return {
        "input_ids": torch.tensor([r["input_ids"] + [pad_id] * (width-len(r["input_ids"])) for r in rows]),
        "attention_mask": torch.tensor([[1] * len(r["input_ids"]) + [0] * (width-len(r["input_ids"])) for r in rows]),
        "labels": torch.tensor([r["labels"] + [-100] * (width-len(r["labels"])) for r in rows]),
    }


@torch.inference_mode()
def evaluate(model, tokenizer, rows, name):
    """Classifica pelo log-score médio da resposta e também gera JSON livremente.

    O ranking entre três respostas permitidas e a geração livre são métricas
    diferentes, reportadas separadamente. A lista de candidatos é idêntica
    antes e depois e não restringe a geração livre.
    """
    model.eval()
    predictions = []
    for index, row in enumerate(rows):
        alternatives = [encode(tokenizer, {**row, "categoria": c}) for c in CATEGORIES]
        batch = collate(alternatives, tokenizer.pad_token_id)
        output = model(**{k: v for k, v in batch.items() if k != "labels"}, use_cache=False)
        losses = F.cross_entropy(
            output.logits[:, :-1, :].float().transpose(1, 2), batch["labels"][:, 1:],
            ignore_index=-100, reduction="none",
        )
        counts = (batch["labels"][:, 1:] != -100).sum(dim=1)
        scores = -(losses.sum(dim=1) / counts)
        predicted = CATEGORIES[int(scores.argmax())]
        inputs = torch.tensor([prompt_ids(tokenizer, row["texto"])])
        generated = model.generate(
            input_ids=inputs, attention_mask=torch.ones_like(inputs),
            max_new_tokens=24, do_sample=False, use_cache=True,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
        )
        text = tokenizer.decode(generated[0, inputs.shape[1]:], skip_special_tokens=True).strip()
        try:
            parsed = json.loads(text)
            valid = isinstance(parsed, dict) and set(parsed) == {"categoria"} and parsed["categoria"] in CATEGORIES
        except (ValueError, TypeError):
            parsed, valid = {}, False
        predictions.append({
            **row, "predicao_ranking": predicted, "resposta_livre": text,
            "json_valido": bool(valid),
            "geracao_correta": bool(valid and parsed["categoria"] == row["categoria"]),
            "scores": {c: float(scores[j]) for j, c in enumerate(CATEGORIES)},
        })
        if (index+1) % 6 == 0:
            print(f"{name}: {index+1}/{len(rows)} exemplos", flush=True)
    metrics = {
        "n": len(rows),
        "acuracia_ranking": sum(p["predicao_ranking"] == p["categoria"] for p in predictions) / len(rows),
        "json_valido": sum(p["json_valido"] for p in predictions) / len(rows),
        "acuracia_geracao_livre": sum(p["geracao_correta"] for p in predictions) / len(rows),
    }
    return metrics, predictions


@torch.inference_mode()
def validation_loss(model, encoded, pad_id):
    model.eval()
    total, tokens = 0., 0
    for i in range(0, len(encoded), 2):
        batch = collate(encoded[i:i+2], pad_id)
        n = int((batch["labels"][:, 1:] != -100).sum())
        loss = model(**batch, use_cache=False).loss
        total += float(loss) * n
        tokens += n
    return total / tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", help="Baixa modelo/tokenizador, sem treinar.")
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=ROOT / "resultados" / "finetuning")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if min(args.steps, args.rank, args.threads) < 1:
        parser.error("steps, rank e threads devem ser positivos")
    started = time.perf_counter()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=args.offline)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, torch_dtype=torch.float32,
        attn_implementation="eager", local_files_only=args.offline,
    ).cpu()
    if args.prepare:
        print(json.dumps({"modelo": MODEL, "revisao": REVISION, "preparado": True}, indent=2))
        return

    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    data_path = ROOT / "dados" / "chamados.json"
    parts = read_partitions(data_path)
    train = [encode(tokenizer, row) for row in parts["train"]]
    validation = [encode(tokenizer, row) for row in parts["validation"]]
    before, predictions_before = evaluate(base, tokenizer, parts["test"], "Antes")
    loss_before = validation_loss(base, validation, tokenizer.pad_token_id)
    print("ANTES:", json.dumps(before), "loss validação", loss_before, flush=True)

    model = get_peft_model(base, LoraConfig(
        task_type="CAUSAL_LM", r=args.rank, lora_alpha=2*args.rank,
        lora_dropout=0.0, bias="none",
        target_modules=["q_proj", "v_proj"],
    ))
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    frozen = [(n, p) for n, p in model.named_parameters() if not p.requires_grad]
    # Hash de TODOS os parâmetros congelados, antes e depois.
    frozen_before = {n: digest(p) for n, p in frozen}
    adapters_before = {n: p.detach().clone() for n, p in trainable}
    if not trainable or any("lora_" not in n for n, _ in trainable):
        raise RuntimeError("A configuração deveria treinar apenas adaptadores LoRA.")
    optimizer = torch.optim.AdamW([p for _, p in trainable], lr=args.lr, weight_decay=0.0)
    history = []
    rng = random.Random(args.seed)
    model.train()
    train_started = time.perf_counter()
    for step in range(1, args.steps+1):
        # Minibatches sorteados apenas do conjunto de treinamento.
        batch = collate(rng.sample(train, 2), tokenizer.pad_token_id)
        optimizer.zero_grad(set_to_none=True)
        loss = model(**batch, use_cache=False).loss
        if not torch.isfinite(loss):
            raise RuntimeError("Loss não finita. Interrompendo sem salvar o adaptador.")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_([p for _, p in trainable], 1.0)
        optimizer.step()
        history.append({"step": step, "loss": float(loss.detach()), "grad_norm": float(norm)})
        if step == 1 or step % 10 == 0:
            print(f"Treino {step}/{args.steps}: loss={loss.item():.4f}", flush=True)
    train_seconds = time.perf_counter() - train_started
    model.eval()
    if any(digest(p) != frozen_before[n] for n, p in frozen):
        raise RuntimeError("Um parâmetro da base congelada mudou.")
    changes = {n: float((p.detach()-adapters_before[n]).abs().max()) for n, p in trainable}
    if not any(changes.values()):
        raise RuntimeError("Nenhum adaptador mudou: não houve ajuste efetivo.")
    after, predictions_after = evaluate(model, tokenizer, parts["test"], "Depois")
    loss_after = validation_loss(model, validation, tokenizer.pad_token_id)
    adapter_path = out / "adaptador"
    model.save_pretrained(adapter_path)
    tokenizer.save_pretrained(adapter_path)
    # Recarregar o adaptador salvo e verificar os tensores, não apenas o arquivo.
    with model.disable_adapter():
        reference_without_adapter = model(**collate(train[:1], tokenizer.pad_token_id), use_cache=False).logits.detach().clone()
    saved = {n: p.detach().clone() for n, p in trainable}
    plain_base = model.unload()
    reloaded = PeftModel.from_pretrained(plain_base, adapter_path).eval()
    for n, p in reloaded.named_parameters():
        if n in saved and not torch.equal(p, saved[n]):
            raise RuntimeError(f"O adaptador recarregado difere: {n}")
    with reloaded.disable_adapter():
        restored_without_adapter = reloaded(**collate(train[:1], tokenizer.pad_token_id), use_cache=False).logits
    if not torch.equal(restored_without_adapter, reference_without_adapter):
        raise RuntimeError("A saída da base sem adaptador mudou após recarregar.")
    report = {
        "modelo": MODEL, "revisao": REVISION, "seed": args.seed,
        "tipo": "LoRA em CPU float32, sem quantização",
        "dados_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "particoes": {k: len(v) for k,v in parts.items()},
        "steps": args.steps, "rank": args.rank, "lr": args.lr,
        "parametros_totais": sum(p.numel() for p in reloaded.parameters()),
        "parametros_treinados": sum(p.numel() for _, p in trainable),
        "base_congelada_verificada": True, "adaptador_mudou": True,
        "adaptador_recarregado_verificado": True,
        "maior_alteracao_por_parametro": changes,
        "antes": before, "depois": after,
        "loss_validacao_antes": loss_before, "loss_validacao_depois": loss_after,
        "treino_segundos": train_seconds, "total_segundos": time.perf_counter()-started,
        "pico_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "torch": torch.__version__,
        "limite": "Dados sintéticos pequenos, uma semente. O teste não serve para selecionar hiperparâmetros.",
    }
    (out/"metricas.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out/"historico.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (out/"predicoes.json").write_text(json.dumps({"antes": predictions_before, "depois": predictions_after}, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out/"comparacao.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["texto","categoria","ranking_antes","ranking_depois","geracao_antes","geracao_depois"])
        writer.writeheader()
        for a,b in zip(predictions_before,predictions_after):
            writer.writerow({"texto":a["texto"],"categoria":a["categoria"],"ranking_antes":a["predicao_ranking"],"ranking_depois":b["predicao_ranking"],"geracao_antes":a["resposta_livre"],"geracao_depois":b["resposta_livre"]})
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,2,figsize=(10,4),layout="constrained")
    axes[0].plot([h["step"] for h in history], [h["loss"] for h in history], color="#1d4d76")
    axes[0].set(xlabel="Passo de treinamento",ylabel="Loss no minibatch",title="Ajuste dos adaptadores LoRA")
    keys = ["acuracia_ranking","json_valido","acuracia_geracao_livre"]
    for offset, metrics, label, color in [(-.18,before,"Antes","#9ba8b4"),(.18,after,"Depois","#1d4d76")]:
        axes[1].bar([i+offset for i in range(3)], [metrics[k] for k in keys],width=.36,label=label,color=color)
    axes[1].set(xticks=range(3),xticklabels=["Categoria\npor ranking","JSON\nválido","Geração\ncorreta"],ylim=(0,1.08),ylabel="Proporção no teste",title="Mesmos 18 chamados de teste")
    axes[1].legend()
    fig.savefig(out/"comparacao.png",dpi=180)
    plt.close(fig)
    print(json.dumps({k:v for k,v in report.items() if k != "maior_alteracao_por_parametro"},ensure_ascii=False,indent=2),flush=True)


if __name__ == "__main__":
    main()

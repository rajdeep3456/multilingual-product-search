"""Build tiny, randomly initialized local transformers for offline plumbing tests."""
from pathlib import Path

from src.data.pipeline import read_json, tokens


def build() -> None:
    import torch
    from sentence_transformers import SentenceTransformer, models
    from transformers import BertConfig, BertForSequenceClassification, BertModel, BertTokenizerFast

    torch.manual_seed(42)
    root = Path("artifacts/fixture_models")
    root.mkdir(parents=True, exist_ok=True)
    data = read_json(Path("tests/fixtures/processed.json"))
    vocabulary = sorted({word for product in data["products"] for word in tokens(product["text"])})
    vocabulary = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *vocabulary]
    vocab = root / "vocab.txt"
    vocab.write_text("\n".join(vocabulary) + "\n", encoding="utf-8")
    tokenizer = BertTokenizerFast(vocab_file=str(vocab), do_lower_case=True, strip_accents=False)
    config = BertConfig(vocab_size=len(tokenizer), hidden_size=32, num_hidden_layers=1,
                        num_attention_heads=4, intermediate_size=64, num_labels=1)
    base = root / "base"
    BertModel(config).save_pretrained(base)
    tokenizer.save_pretrained(base)
    transformer = models.Transformer(str(base), max_seq_length=48)
    pooling = models.Pooling(transformer.get_word_embedding_dimension())
    SentenceTransformer(modules=[transformer, pooling], device="cpu").save_pretrained(str(root / "encoder"))
    BertForSequenceClassification(config).save_pretrained(root / "reranker")
    tokenizer.save_pretrained(root / "reranker")


if __name__ == "__main__":
    build()

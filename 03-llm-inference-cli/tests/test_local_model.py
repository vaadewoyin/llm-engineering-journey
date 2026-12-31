from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from llm_cli.config import GenConfig
from llm_cli.generate import GenerationEngine


def test_local_model_generation(tmp_path):
    d = str(tmp_path)
    vocab = {"<pad>": 0, "<unk>": 1, "hello": 2, "world": 3}
    tok = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    t = PreTrainedTokenizerFast(
        tokenizer_object=tok, unk_token="<unk>", pad_token="<pad>"
    )
    t.chat_template = "{% for m in messages %}{{ m['content'] }} {% endfor %}"
    t.save_pretrained(d)
    model = GPT2LMHeadModel(
        GPT2Config(
            n_layer=1,
            n_head=1,
            n_embd=8,
            n_positions=32,
            vocab_size=len(vocab),
            bos_token_id=2,
            eos_token_id=None,
            pad_token_id=0,
        )
    )
    model.save_pretrained(d)
    engine = GenerationEngine(
        GenConfig(
            model_id=d,
            system_prompt="hello",
            do_sample=False,
            streamer=False,
            max_new_tokens=2,
        )
    )
    assert engine.generate("world")["outputs"].shape == (2,)

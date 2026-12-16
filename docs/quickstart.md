# Install and use, in six steps

Six steps, from a fresh machine to verified answers. Each is detailed in [docs/usage.md](usage.md).

**1. Install.** One command: it checks the machine (Rust 1.99+, Python 3.10+, AVX2), builds and tests bankML,
fetches llama.cpp b11192 (sha256-checked, used as the oracle and the fallback engine), imports Bonsai-8B and verifies
it, and starts Savante's page. Nothing needs sudo.

```sh
git clone https://github.com/cryptoAGI/bankml && cd bankml
./install.sh                     # or: bash install.sh
```

**2. Talk to Savante.** Open **http://127.0.0.1:7873** (this computer only). `./install.sh status` shows what runs and
which model was verified; `./install.sh stop` stops it all; `./install.sh start --view` adds a read-only page for
your network.

**3. Serve a model yourself.** `bankml serve` refuses to start unless the file passes the guard and its sha256 equals
its `FORK.json` pin. `--native` answers from bankML's own forward pass; `--registry` serves every pinned model by name,
one resident at a time, each verified again when it loads.

```sh
target/release/bankml verify .models/Bonsai-8B-Q1_0.gguf --fork FORK.json        # the gate, on its own
target/release/bankml serve  .models/Bonsai-8B-Q1_0.gguf --fork FORK.json --native --registry --ctx 2048
```

**4. Ask it, the OpenAI way or the Ollama way** (it listens on `127.0.0.1:18093`; POSTs need
`Content-Type: application/json`). Every answer carries a `bankml_receipt`: the model's sha256, the request's and the
answer's.

```sh
curl -s 127.0.0.1:18093/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say hello."}],"max_tokens":32,"repeat_penalty":1.3}'
curl -s 127.0.0.1:18093/api/chat -H 'Content-Type: application/json' \
  -d '{"model":"bonsai-8b-q1_0","messages":[{"role":"user","content":"Name a cat."}],"stream":false,
       "format":{"type":"object","properties":{"name":{"type":"string"}},"required":["name"]}}'
```

**5. Make your own model.** `bankml convert` turns a merged safetensors directory into a GGUF byte-identical to
llama.cpp's converter; `bankml create` lays a Modelfile's persona over a pinned model as a verified layer.

```sh
target/release/bankml create mymodel -f Modelfile     # FROM a pinned GGUF, a name, or a safetensors directory
```

**6. Check it, and build it by hand.**

```sh
cargo build --release && cargo test --release          # offline unit and end-to-end tests
target/release/bankml version                          # the build; `bankml gpu` lists the video cards it may use
```

From another program: [docs/CAPI.md](CAPI.md) (`libbankml`, `bankml.h`). As an Ollama for mindX:
[docs/OLLAMA.md](OLLAMA.md). What each source file does, and its limits: [docs/modules/](modules/).

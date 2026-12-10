# Prefix caches

A coding agent starts every conversation with the same context: its system prompt and its tools, 10k to 50k tokens.
The server keeps the state after that shared prefix in its prompt cache, so only the first request on a machine
waits for it. A prefix cache is that state computed once, elsewhere, for a model, and downloaded with it: the first
request of Claude Code or Codex then starts after the prefix too.

## What makes a prefix cache usable

A prefix cache is a cached prompt file (`*.prompt`, the format of `--cache-disk`) whose tokens are the shared prefix
of an app's requests as the server renders them. The server uses one only when a request starts with exactly those
tokens, so a prefix cache made for another version of an app, another system or another chat template is never
restored; it is just not used.

The state in it is what the model computed for those tokens. Another backend, another machine or another build
computes the same values up to rounding, as a GPU and a CPU do, and the server takes those differences as it takes
them between its own prompt passes. A prefix cache is a file of a server's prompt cache on disk, whose fingerprint
is

    prefix-cache 1|[settings=<hash>|]<size>:<header hash>,...|<model description>[|mtp=<mtp id>]|<build>|adapter-cache=1

with the size and an FNV-1a hash of the header (the metadata and the tensor list) of each base file the model is loaded
from, the other files of a split model included, an optional `|mtp=<mtp id>` when an MTP head is loaded, and the build
that saved it. A server reuses files of its own writable prompt cache across compatible engine builds when the base
model identity, runtime settings, exact MTP head, and adapter provenance (`|adapter-cache=1`, plus exact `|lora=` key
for adapted states) match, validating binary state layout before restoring. For read-only prefix caches, it compares the
base model fingerprint up to `|mtp=` / `|<build>`. For `qwen4exp`, a prefix
cache saved with an MTP head serves both MTP servers (any MTP quantization of the same base model) and non-MTP servers
(which validate and skip the trailing MTP KV layer and hidden state in both full states and partial checkpoints); a
prefix cache saved without MTP is not used by an MTP server. Where the files are and when they were written are not in
it. A state saved with another layout (another KV type, or flash attention on where it was off) fails to restore; the
server then leaves that file and processes the prefix itself.

The optional `settings=<hash>|` field binds runtime settings that change computed state values: GGUF metadata
overrides, RoPE or YaRN parameters, attention type, applied control vectors, quantized KV caches stored without
Hadamard rotation (`LLAMA_ATTN_ROT_DISABLE`), and LongRoPE short/long factor selection. Default-settings servers omit
the field, so existing published prefix caches keep their fingerprint. The publisher rejects files carrying
`settings=`.

Writable prompt caches keep base-model and ordinary LoRA states separate. Reuse with active LoRA requires
matching adapter contents and exact scales. Active aLoRA states stay local to their slot, where activation
position governs reuse. Older writable files without adapter provenance are rebuilt on the first launch
with the new cache fingerprint. New published prefixes must carry the adapter-aware base fingerprint
(ending in `|adapter-cache=1`). Previously published base prefixes remain readable after verification
against their published sizes and SHA-256 digests.

Explicit slot saves also record the model, build, and effective adapter key. Restoring a compatible
save keeps its state available to automatic or pinned slot selection. A request with a different
adapter recomputes the prompt. The server rejects older explicit slot files without provenance.

## The server

`--prefix-cache DIR` names the directory of a model's prefix caches. The server reads the `*.prompt` files there
whose fingerprint is the model's, and looks for a state among them as among its own cached prompts. It never writes,
removes or evicts them, and they do not count against `--cache-disk-mib`. It reads the directory again when the
directory changes, so a file that arrives while the server runs serves the next request.

Servers without causal attention (`--attention non-causal` or non-causal models) disable prompt caching, prefix
caches, context checkpoints, and slot reuse. States whose KV rows were moved by `--context-shift` or `--cache-reuse`
are not saved to the prompt cache, drop invalidated checkpoints, and restrict subsequent slot reuse to rows that
remained in place. A `--swa-full` server restoring a compact sliding-window cache validates retained sliding rows
against the model's SWA mask and falls back to an eligible checkpoint or full prompt evaluation when required rows
are absent.

`chela-server serve` passes `<cache directory>/prefix-cache/<model>`, beside the prompt caches
(`<cache directory>/prompts/<model>`), `<model>` being the model's first file name without the shard suffix and
`.gguf`. The cache directory is `~/Library/Caches/chelaserver` on macOS and `%LOCALAPPDATA%\chelaserver` on Windows.

## The list

The published prefix caches are listed at `https://appapi.wici.ai/versioning/inferssd/config/prefix-cache.json`:

```json
{
  "schema": "chelaserver-prefix-cache 1",
  "files": [
    {
      "engines": ["<40-hex engine commit>", "..."],
      "os": "windows",
      "model": "Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf",
      "app": "claude-code",
      "app_version": "2.1.328",
      "kind": "chat",
      "profile_id": "20261202-e1",
      "tokens": 10592,
      "size": 283085613,
      "sha256": "<64-hex>",
      "url": "https://cdn.wici.ai/apps/inferssd/prefix-cache-<sha256>.prompt"
    }
  ],
  "profiles": [
    {
      "engines": ["<40-hex engine commit>", "..."],
      "profile_id": "20261202-e1",
      "apps": ["chatgpt-desktop", "claude-code", "claude-cowork", "claude-desktop-code", "codex"],
      "size": 494190,
      "sha256": "<64-hex>",
      "url": "https://cdn.wici.ai/apps/inferssd/prefix-profile-<sha256>.json"
    }
  ]
}
```

- `engines` are the engine commits (`chela-server --version --json`, `revision`) the file is published for.
- `min_engine_build` / `max_engine_build` (optional positive integers) specify an inclusive range of engine build
  numbers (`<build>` in `<yymmdd>.<build>`) that may use an entry. Newer clients match an entry when either
  `engines` contains the installed `revision` or the installed build falls within `[min_engine_build, max_engine_build]`,
  while older clients continue matching `engines`.
- `os` is the system the app ran on: an app's prompt names it, in its paths and its tools.
- `model` is the model's first GGUF file, the one `chela-server serve -m` takes.
- `kind` (optional) names the request kind (`chat`, `title`, `codex-cli`, `code`, `cowork`) so clients can download
  chat caches ahead of auxiliary title caches.
- `profiles` (optional) lists external app compatibility profiles (`schema: "chelaserver-app-profile 1"`) synced beside
  the `.prompt` files in `--prefix-cache DIR`, allowing app compatibility updates and epoch transitions without a new
  engine release. An empty `engines` list applies to all profile-aware engine revisions; otherwise `engines` pins the
  profile to those commits (`--profile-engine`).
- Files are named by their SHA-256 and never change.

The WiCi AI desktop app keeps each local model's prefix-cache directory to the files the list names for the installed engine and
the system: it downloads them right after the model, checks the list again every hour, and removes the files the list
no longer names and the directories of models that are gone. While the list names the installed engine nowhere, as
for an engine published within the last hour, it leaves the directory as it is. Offline it changes nothing.

## Making them

A prefix cache is made by running the app's request through a server of the published engine with an empty prompt
cache and `--checkpoint-branch-points`: the server saves the state after the shared prefix. The request is the one the
app sends on that system with the configuration the desktop app gives it, with the user's identifiers already replaced
by the server's stand-ins (`tools/server/chelaserver/identifiers.h`), so the tokens are the ones every user's server
renders.

The state carries checkpoints where the prompts of other users or setups are likely to part: where the tools start,
where each group of tools ends (a namespace such as the ChatGPT desktop app's `functions` or `collaboration`, an MCP
server, a run of the app's other tools), and where the data in the user's context starts. A group of fewer than 512
tokens gets none of its own: resuming at the point before it costs little more. A sliding-window model, such as Gemma
4, keeps these checkpoints on every server. Supported Qwen3-Next and Qwen3.5/3.6 hybrid models can save a state only
between prompt batches, and every extra batch reads the model's weights once more. A server keeps the point where the
context data starts during a single-sequence text ubatch, and the other points only with `--checkpoint-branch-points`,
which the server that makes the prefix caches runs with. The checkpoints then come with the prefix cache to every
user, and a request that parts in the middle of the tools resumes at the group before. A request of the same app and
setup that parts where the context data starts, in the app's other mode or with commands the user approved, can resume
from that checkpoint. So can one with MCP servers of the user's own: in Codex and ChatGPT desktop app requests the
server offers their tools as text with that data, at the end of the user's context, and the template's tool list at
the top of the prompt keeps the tools every user has, the app's own and those of the MCP servers another installed app
adds, which the server gives every request. The model still calls them as any other tool. Codex's list of skills is
split the same way: only Codex's system skills stay, and every other skill goes to the end of the context, the
plugins' too. The ChatGPT desktop app's plugins update on their own, and a plugin of the user's account can take the
place of one the app bundles, so they differ from one user to the next.

The stand-ins are those of the system the server runs on, so a server renders another system's requests as that
system's servers do only when told which system they come from. With `CHELASERVER_IDENTIFIERS_OS` set to `macos`,
`windows` or `linux`, the server uses that system's stand-ins and spellings for the home directory in `HOME`
(`USERPROFILE` for `windows`) and, for `macos`, the temporary directory in `TMPDIR`, and that system's text where an
app version describes a tool differently on each system (`tools/server/chelaserver/app-versions.h`): set them to the
folders the app ran with, and a faster machine of any system makes the prefix caches of all of them. Only the state's
numbers then differ, as between two backends.

The descriptions of an app's own tools and skills come from the version the published prefix caches were made from,
matched per tool by name and JSON schema contract digest (`schema_sha256`, computed after stripping description
strings). `scripts/app-texts.py` extracts each app's tool contracts, descriptions, skill descriptions and canonical
rendered tool order into an `chelaserver-app-profile 1` table (`tools/server/chelaserver/app-texts.json` as the built-in
default, or external `profile-*.json` / `prefix-profile-*.json` files synced into `--prefix-cache DIR` and reloaded
automatically on directory changes). Each app entry sets a `min_version` and an optional `max_version` (unset for
forward-open compatibility with newer minor updates) plus optional per-tool `max_version` caps. When a request's tool
matches its `schema_sha256`, its descriptions become the profile's and it stays in canonical tool order; a tool whose
schema changed or a newly added built-in tool keeps its sent schema and description and moves to the end of the tool
list after a branch point, preserving the cached prefix for all unchanged tools. Large contiguous tool groups also
receive intermediate branch points, and per-machine shell lines in Codex and Claude environment blocks move to the end
alongside the date. Use `scripts/check-app-profile-diff.py` to classify newly captured app versions into L0 (auto
compatible), L1 (isolated tool additions or schema changes) or L2 (new epoch needed).

For a new engine, compatible releases automatically carry forward published prefix caches and app profiles during
the Release workflow via `scripts/publish-prefix-caches.py --register-engine <commit> --from-engine auto` (with
optional `--exclude-model <glob>` when a release changes a specific model family's rendered prompt or KV layout).
When a model's rendered prompt or KV state changes, regenerate its prefix caches and publish them: if a new state
differs from the published one by no more than two backends differ, the file is kept and the new engine is added to
its `engines`; otherwise the new file is published for it. A state computed twice on one GPU is not the same bytes
either, so the comparison is by size of difference, not equality.

The publisher updates the entry for the requested system, model, app, app version, and file SHA-256. It can add an
engine to an existing legacy entry when the size and SHA-256 match both that entry and the native import inventory
in the named engine commit. Fetch the engine commits before publishing so the publisher can inspect their source.
The publisher keeps the existing download and verifies the bytes it serves before writing the updated list.

## Prefill before the first chat

Once the model server is ready, a client can POST a JSON object to `/prewarm`.
Set `sha256` to a published prefix digest, supply a text Responses recipe, or
supply both. The server resolves the digest in the loaded model's validated
prefix index. A recipe uses the Responses converter, active app profile, model
template and tokenizer. Each message can use a string or an array of
`input_text` parts. Supply the representative client's `user_agent`, its
leading system or developer messages and a placeholder user turn. The evaluated
prefix ends at the template's shared or context boundary. The placeholder and
generation prompt stay outside the saved state.

```json
{"user_agent":"codex-tui/0.173.0 (prewarm)","responses":{"input":[{"role":"developer","content":"The client's standing instructions."},{"role":"user","content":"Hello"}]}}
```

The response reports `cached_tokens` and `evaluated_tokens`. Prewarming produces
no output tokens or chat usage event. The slot retains the prefix, and the
ordinary writable prompt cache saves it subject to its capacity and admission
rules. Interactive inference can interrupt it between batches. A busy or
interrupted warmup returns HTTP 503. A missing compatible target returns HTTP
400. Clients may also cancel the HTTP request. A successful warmup describes
the sample; the actual first request determines how many tokens it can reuse.

## Pinned published prefixes and prefill time cap

A caller can send `X-WiCi-Prefill-Prefix` with the 64-character lowercase SHA-256 of a read-only
`.prompt` file in `--prefix-cache`. On an ordinary text chat (no media, no active LoRA, `n = 1`),
`oaicompat_chat_params_parse` records the structural splice boundaries already derived by the request
converters (`system_context`, `user_context` or `system_only`) and, when user MCP tools were separated
into text (`chelaserver_context_tools`), the matching shown-only reply parser and grammar.

When the named `.prompt` file is available and restorable within the slot's context, the server pins
the leading app-owned prefix to a validated checkpoint of that published state while keeping the
request's own user context (custom skills, personal MCP tools, project reminders), runtime environment
(working directory, date, time zone), identifier stand-in mappings, and full dialogue history. Client
prompt updates therefore keep reusing the pinned published cache until a newer `.prompt` is published.

If a pinned first turn still has optional user-owned context whose uncached prefill is projected at
40 seconds or more—measured live inside the regular full-width `n_ubatch` graph at sparse layer
checkpoints (skipping warm-up layers, with zero extra batch splitting or re-prefill when under the
cap)—the server aborts the slow batch early and retries with those optional user-owned additions
trimmed, along with their separated reply-parser tool entries, while retaining the published prefix,
runtime environment, and dialogue. It only aborts when the trimmed tail is strictly shorter than the
remaining uncached work, and falls back to between-batch timing on concurrent multi-slot batches.
Follow-ups in a trimmed conversation stay trimmed (up to 128 hashed conversation identifiers per model
load) so they continue hitting the matching live slot and cached opening. If the published file is
missing, incompatible, refused, or does not fit the context, the original request runs unchanged.

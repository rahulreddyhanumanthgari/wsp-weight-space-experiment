# Agent guide

Read `README.md` for what this project is and how to run it, and `context.txt` for the experiment brief. This file adds the rules and the current state.

## How the work is split
- **Local machine:** orchestration (`run_lambda.sh`), Labcorp reference checks (`labcorp_check/`), git.
- **GPU machine (`~/wsp/` on Lambda):** everything in `remote/`. Use `./run_lambda.sh <stage>`; don't copy files by hand.
- Connection settings come from `.env` (template: `.env.example`). If `.env` is missing or the SSH key is rejected, stop and ask the user. Do not guess keys or reuse keys from other projects without the user's say-so.

## Rules
- Never print, commit or send secrets: `.env`, `*.pem`, API keys. Read `.env` only through `run_lambda.sh` or by variable name.
- Before any paid API run (Astra / OpenAI, Bedrock), state the expected cost and get a spending cap from the user. Enforce the cap in code and report actual cost after the first steps.
- Remind the user that the Lambda instance bills until terminated; never terminate it yourself unless asked.
- Keep both checkpoints on identical tokenizer, chat template, dtype and decoding for every paired comparison. Record any deviation (token budget, engine, dtype) in the results.
- Claim only what ran. Keep failures and equal outcomes in the results.

## Step 5 (own weight edit): rules from the brief
- Target agreed with the user: with the **short** catalog records, make the original model answer **005009** for "CBC with differential and reflex to peripheral smear review" through a weight edit alone.
- Before editing, write a reserved set (fresh paraphrases + controls the original already gets right) and keep it and its labels out of the editor's inputs.
- Start from a clean copy of the original checkpoint. Propose one explicit tensor edit; record tensor, slice, operation and magnitude, saved as a delta that can be replayed and reversed.
- No answer key in generation code, no prompt changes between checkpoints, no optimizer training.
- Freeze the edit (hash it) before scoring the reserved set. Report corrected errors, new errors, unchanged answers.
- Editor options discussed: Astra (OpenAI, matches the paper), a Bedrock model, or the coding assistant itself. Record which one was used.

## Status (2026-11-28)
Steps 1-4 done and in the notebook; Way 1 (rich records) done: 12/12 agreement with Labcorp's Test Finder. Step 5 not started; waiting on the user's choice of editor and spending cap.

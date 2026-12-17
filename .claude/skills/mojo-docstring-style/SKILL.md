---
name: mojo-docstring-style
description: "Applies Modular's Mojo docstring style guide, with this project's exceptions, to doc strings. Use when writing, reviewing, or fixing a doc string in this repository (package, module, struct, trait, field, comptime alias, function, or method), and when mojo doc --diagnose-missing-doc-strings or a doc-check task warns. Use it together with mojo-syntax and mojo-code-style."
---

# Mojo doc string style

This project follows Modular's
[docstring style guide](https://github.com/modular/modular/blob/main/Mojo/docs/contributing/stdlib/docstring-style-guide.md), copied whole
in `references/docstring-style-guide.md`. This file condenses it and
says where this project departs from it. Read the reference for the
reasoning, the per-level examples, and any case not covered here.

## Precedence

1. The compiler, for the toolchain `pixi.toml` and `pixi.lock` pin. The
   guide tracks Mojo's `main` branch; when this project's Mojo rejects a
   construct the guide prefers, write what compiles.
2. This project's rules: the "This project" section below and the files
   it names. Where they differ from the guide, they win.
3. The guide.

Apply the guide to new and changed code. Don't restyle code you aren't
otherwise changing unless the user asks: a style migration is a change of
its own.

## The guide in brief

- **Coverage.** Every public package (in `__init__.mojo`), module,
  struct, trait, field, parametric alias, function, and method needs a
  doc string, dunders included. Names starting with `_` (other than
  dunders), `@doc_hidden` symbols, and nested functions are exempt.
- **Shape.** A one-sentence summary ending with a period; a blank line;
  body prose; then named sections.
- **Summary.** A present-tense verb phrase with no subject, in the third
  person ("Returns ...", not "Return ..."). Types, traits, fields, and
  aliases may use a noun phrase. It doesn't repeat the symbol's name and
  never opens with "This function", "This struct", or "This module".
- **Body.** What a caller needs that the summary and sections don't
  give: guarantees, edge cases, relation to other APIs, observable cost.
  Prose, not new headings; no `Notes:` section. Italicize a new concept
  at first use; link papers and standards.
- **Sections.** Only those that apply, each once, in this order:
  `Parameters:`, `Args:`, `Returns:`, `Raises:`, `Preconditions:`,
  `Constraints:`, `Safety:`, then `Performance:`, `See:`, `Examples:`.
  - `Parameters:` and `Args:`: one `name: Description.` per entry, in
    declaration order, starting with a capital and ending with a
    period; a default stated inline, "(defaults to 0)"; continuation
    lines indented 4 more. Mark infer-only parameters as inferred.
    Don't list `out` arguments.
  - `Returns:` is a sentence ("A reference to the first element."). A
    function that returns nothing has no `Returns:`.
  - `Raises:` names each error type: `ErrorType: If <condition>.`
  - `Preconditions:` (always plural) is for a runtime check that aborts;
    `Constraints:` for compile-time ones (`where`, `comptime assert`);
    `Safety:` only where misuse is undefined behavior.
  - `Examples:` comes last. Its fenced `mojo` block is aligned with the
    section name, after a blank line; variables have concrete names, and
    results appear as `# value` comments.
- **Fields and aliases.** The doc string goes after the `var` or
  `comptime` declaration.
- **Package and module doc strings** orient: why the code exists, when
  to use it, how its parts relate. No inventory of symbols.
- **Wrapping.** 80 columns, counting indentation and the quotes;
  `mojo format` doesn't reflow doc string prose, so wrap by hand.
- **Markup.** Backticks for keywords, names, arguments, and expressions;
  other functions written `name()`. Math as KaTeX display blocks
  (`$$...$$`, backslashes doubled), not inline `$...$`.
- **Voice.** Flat and precise; one idea per sentence; second person
  only for guidance in the body. American English. Write "for example"
  and "that is"; no "note that", "simply", "easily", "obviously",
  "just", or humor. State what is true now, not plans.
- **Terms.** *argument* (run time) and *parameter* (compile time),
  *struct*, *trait*, *conform to* (struct to trait), *refine* (trait to
  trait).
- **Checking.** `mojo doc --diagnose-missing-doc-strings` reports
  missing doc strings and sections; it doesn't check summaries, order,
  or wording. Review does.

## This project

AGENTS.md asks for Google-style doc strings on public symbols. Module
doc strings here open by naming the module ("The tensor API
(`minigrad.tensor`).") and explain how its parts work together; keep
that form in existing modules, and follow the guide elsewhere.

There is no doc-check task, and the code base already carries about
800 `mojo doc` warnings. Add none: every public symbol you write or
change gets a complete doc string. To see one file's warnings:

```sh
pixi run mojo doc --diagnose-missing-doc-strings -o /dev/null minigrad \
    2>&1 | grep -A2 'minigrad/tensor.mojo'
```

## Refreshing the guide

`references/docstring-style-guide.md` is the upstream
[`docstring-style-guide.md`](https://github.com/modular/modular/blob/main/Mojo/docs/contributing/stdlib/docstring-style-guide.md) at modular/modular `88c25bf02d9`
(2026-12-16), unchanged. To update it, from the repository root:

```sh
git -C ~/src/mojo/repos/modular fetch origin main
git -C ~/src/mojo/repos/modular show \
    origin/main:Mojo/docs/contributing/stdlib/docstring-style-guide.md \
    > .claude/skills/mojo-docstring-style/references/docstring-style-guide.md
```

Then update the summary above and check "This project" for new conflicts.

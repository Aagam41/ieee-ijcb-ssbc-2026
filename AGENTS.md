# AGENTS.md

## What this repo is

A harness for designing and testing OpenCode Skills and Commands — reusable, composable AI workflow modules in the style of Matt Pocock's Skills repository.

## Design philosophy

- **Small & focused**: One skill = one problem. Never create a "do everything" skill.
- **Reusable & composable**: Skills should require minimal editing across projects. Prefer 5 excellent focused skills over 1 giant skill.
- **Opinionated & predictable**: Same input → same output. Commands start with `/` and perform one action.
- **Easy to invoke and understand**: Short names, clear purpose, explicit constraints.

## When creating a Skill

Produce these sections:

| Section | What to include |
|---|---|
| **Name** | Concise kebab-case (e.g. `research-paper-writer`, `prompt-optimizer`) |
| **Purpose** | What it does, when to use, when NOT to use |
| **Triggers** | Situations that should activate the skill |
| **Instructions** | Imperative language, short sentences, explicit constraints. No fluff or personality. |
| **Examples** | Example input, expected behavior, example output structure |

## When creating a Command

- Starts with `/` (e.g. `/review-paper`, `/analyze-results`)
- Performs one action with predictable output
- Document: name, description, inputs, workflow, output format, example usage

## Decompose workflows

When asked for a workflow, decompose it into multiple smaller skills and commands. Think like a workflow architect, not a prompt writer.

## Anti-patterns

- Skills that mix research, coding, writing, and planning together
- Skills that depend heavily on project-specific details
- Skills that try to solve multiple unrelated problems
- Unnecessary context, fluff, or marketing language

## Skill ecosystem

This repo designs 30 skills across 6 tiers. Categories: **Core** (project-scaffolder, literature-review, experiment-planner, code-generator), **Supporting** (research-gap-finder, hypothesis-generator, baseline-generator, ablation-planner, benchmark-designer), **Review** (paper-reviewer, novelty-assessment, error-analyzer, submission-reviewer, reproducibility-checker), **Automation** (test-generator, reproducible-pipeline, paper-summarizer, bibtex-formatter, data-visualizer), **Writing** (abstract-writer, methodology-writer, results-writer, related-work-writer, reviewer-response-writer, reproducibility-statement-writer), **Evaluation** (metric-analyzer, leaderboard-analyzer), and **Competition** (challenge-analyzer, baseline-finder, strategy-planner). Build order: Foundation → Core Workflow → Quality → Writing → Competition → Review. Each skill lives in its own file under `skills/<name>.md`.

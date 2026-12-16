# Prompt files

Place the two original prompt files here using these exact names:

- `translation_prompt_data.txt`
- `curation_prompt_data.txt`

The first line may optionally be `Model: ...`; PromptLoader removes it before sending the prompt. Keep the system prompt stable across records to maximize vLLM prefix-cache reuse. The curation prompt may use the `{WORLD_LOGIC}`, `{BRIDGE_FAMILY}`, `{UNUSUALITY_LEVEL}`, `{TONE}`, `{DETAIL_FOCUS}`, `{ENDING_HOOK}`, `{RECENTLY_USED_MECHANISMS}`, and `{DETAIL_DENSITY}` placeholders.

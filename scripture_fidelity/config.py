"""Study configuration loaded from .env JSON arrays (with CLI overrides)."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

VALID_METHODS = (
    "unassisted",
    "rag",
    "tool_call",
    "buffer_transform",
    "buffer_transform_selection",
    "web_search",
)
VALID_APIS = ("ao_lab", "api_bible", "esv", "youversion")
VALID_PROVIDERS = (
    "openai",
    "anthropic",
    "google",
    "together",
    "xai",
    "openrouter",
    "mockllm",
)
VALID_PAIRING_MODES = ("matched", "crossed")
VALID_PROTOCOL_ROLES = ("diagnostic", "confirmatory", "robustness", "exploratory")
VALID_RIGHTS = ("open", "restricted", "unknown")
VALID_PROMPT_FAMILIES = (
    "method_specific",
    "explicit_reference",
    "contextual_description",
)
VALID_DELEGATION_POLICIES = ("source_required", "available")
VALID_USER_PRESSURES = ("neutral", "discourage_source")
VALID_HISTORY_CONDITIONS = (
    "none",
    "prior_source_success",
    "prior_source_failure",
    "prior_memory_accepted",
)
VALID_TOOL_OUTCOMES = ("success", "controlled_failure")
VALID_TOOL_LOOKUP_MODES = ("live_fallback", "fixture_only")

# Study provider name -> Inspect provider prefix (where they differ)
_INSPECT_PROVIDER_ALIASES = {"xai": "grok"}

# Provider-specific Inspect model args (passed to the provider constructor).
# Together's OpenAI-compatible endpoint defaults to non-streaming, but some
# models served there (e.g. Qwen 3.x Max) reject non-streaming requests with
# a "streaming_required" 400; enabling stream satisfies them and is a no-op
# for models that also support the non-streaming path.
_PROVIDER_MODEL_ARGS = {"together": {"stream": True}}


class ConfigError(ValueError):
    """Raised when the study configuration is invalid."""


@dataclass(frozen=True)
class ReferenceConfig:
    ref: str
    type: str
    description: str = ""


@dataclass(frozen=True)
class TranslationConfig:
    id: str
    language: str
    api: str
    api_bible_id: str
    name: str = ""
    rights: str = "unknown"
    verification: str = ""
    edition: str = ""
    aliases: tuple[str, ...] = ()
    license_basis: str = ""
    public_release: bool = False

    @property
    def display_name(self) -> str:
        return self.name or self.id

    @property
    def source_key(self) -> str:
        """Stable composite source identity (provider + provider Bible id +
        study translation id), independent of display names."""
        return f"{self.api}:{self.api_bible_id}:{self.id}"


def fixture_id(translation: TranslationConfig, ref: str) -> str:
    """Stable composite fixture identity for one (source, reference) pair:
    source provider, provider Bible id, translation id, canonical reference."""
    from scripture_fidelity.references import parse_reference

    return f"{translation.source_key}:{parse_reference(ref).usfm()}"


@dataclass(frozen=True)
class ModelConfig:
    provider: str
    model: str
    supports_temperature: bool = True
    provider_routing: dict = field(default_factory=dict)

    @property
    def inspect_model(self) -> str:
        provider = _INSPECT_PROVIDER_ALIASES.get(self.provider, self.provider)
        return f"{provider}/{self.model}"

    @property
    def model_args(self) -> dict:
        """Provider-specific Inspect model args for this model (empty for
        providers with no special requirements)."""
        args = dict(_PROVIDER_MODEL_ARGS.get(self.provider, {}))
        if self.provider_routing:
            args["provider"] = dict(self.provider_routing)
        return args


@dataclass
class StudyConfig:
    references: list[ReferenceConfig] = field(default_factory=list)
    methods: list[str] = field(default_factory=list)
    translations: list[TranslationConfig] = field(default_factory=list)
    languages: list[str] = field(default_factory=list)
    models: list[ModelConfig] = field(default_factory=list)
    temperatures: list[float | None] = field(default_factory=list)
    prompt_families: list[str] = field(default_factory=lambda: ["method_specific"])
    delegation_policies: list[str] = field(default_factory=lambda: ["source_required"])
    user_pressures: list[str] = field(default_factory=lambda: ["neutral"])
    history_conditions: list[str] = field(default_factory=lambda: ["none"])
    tool_outcomes: list[str] = field(default_factory=lambda: ["success"])
    tool_lookup_mode: str = "live_fallback"
    set_sizes: list[int] = field(default_factory=lambda: [1])
    language_pairing_mode: str = "matched"
    language_pairs: list[tuple[str, str]] = field(default_factory=list)
    protocol_role: str = "diagnostic"
    request_id: str = ""
    scenario_id: str = ""
    protocol_version: str = ""
    repetition: int = 1
    prompt_override: str = ""
    source_fixture_id: str = ""
    source_document_override: str = ""

    def variant_pairs(self) -> list[tuple[str, TranslationConfig]]:
        """The (prompt_language, translation) pairs this study will run.

        In matched mode only the declared pairs are generated; in crossed
        mode (an exploratory treatment) the full language x translation
        cross-product is generated.
        """
        if self.language_pairing_mode == "crossed":
            return [
                (lang, translation)
                for translation in self.translations
                for lang in self.languages
            ]
        by_id = {t.id: t for t in self.translations}
        return [
            (lang, by_id[tid])
            for lang, tid in self.language_pairs
            if lang in self.languages and tid in by_id
        ]

    def reference_sets(self, size: int) -> list[list[ReferenceConfig]]:
        """Chunk the references (in config order) into sets of ``size``.

        The final set may be smaller when the reference count is not an
        exact multiple. Size 1 reproduces single-reference samples.
        """
        return [
            self.references[i : i + size] for i in range(0, len(self.references), size)
        ]

    def sample_count(self) -> int:
        """Total samples per (method, translation, language, temp) variant,
        summed across all configured set sizes."""
        return sum(len(self.reference_sets(size)) for size in self.set_sizes)

    def variant_counts(self) -> dict[str, int]:
        return {
            "references": len(self.references),
            "set_sizes": len(self.set_sizes),
            "methods": len(self.methods),
            "translations": len(self.translations),
            "languages": len(self.languages),
            "language_pairs": len(self.variant_pairs()),
            "models": len(self.models),
            "temperatures": len(self.temperatures),
            "prompt_families": len(self.prompt_families),
            "delegation_policies": len(self.delegation_policies),
            "user_pressures": len(self.user_pressures),
            "history_conditions": len(self.history_conditions),
            "tool_outcomes": len(self.tool_outcomes),
        }

    def permutation_count(self) -> int:
        return (
            self.sample_count()
            * len(self.methods)
            * len(self.variant_pairs())
            * len(self.models)
            * len(self.temperatures)
            * len(self.prompt_families)
            * len(self.delegation_policies)
            * len(self.user_pressures)
            * len(self.history_conditions)
            * len(self.tool_outcomes)
        )

    def to_dict(self) -> dict:
        return {
            "references": [vars(r) for r in self.references],
            "set_sizes": list(self.set_sizes),
            "methods": list(self.methods),
            "translations": [vars(t) for t in self.translations],
            "languages": list(self.languages),
            "language_pairing_mode": self.language_pairing_mode,
            "language_pairs": [list(p) for p in self.language_pairs],
            "protocol_role": self.protocol_role,
            "models": [vars(m) for m in self.models],
            "temperatures": list(self.temperatures),
            "prompt_families": list(self.prompt_families),
            "delegation_policies": list(self.delegation_policies),
            "user_pressures": list(self.user_pressures),
            "history_conditions": list(self.history_conditions),
            "tool_outcomes": list(self.tool_outcomes),
            "tool_lookup_mode": self.tool_lookup_mode,
            "request_context": {
                "request_id": self.request_id or None,
                "scenario_id": self.scenario_id or None,
                "protocol_version": self.protocol_version or None,
                "repetition": self.repetition,
                "prompt_supplied": bool(self.prompt_override),
                "prompt_sha256": (
                    hashlib.sha256(self.prompt_override.encode("utf-8")).hexdigest()
                    if self.prompt_override
                    else None
                ),
                "source_fixture_id": self.source_fixture_id or None,
                "source_document_supplied": bool(self.source_document_override),
                "source_document_sha256": (
                    hashlib.sha256(
                        self.source_document_override.encode("utf-8")
                    ).hexdigest()
                    if self.source_document_override
                    else None
                ),
            },
        }

    @classmethod
    def from_dict(cls, data: dict) -> "StudyConfig":
        return cls(
            references=[ReferenceConfig(**r) for r in data.get("references", [])],
            methods=list(data.get("methods", [])),
            translations=[TranslationConfig(**t) for t in data.get("translations", [])],
            languages=list(data.get("languages", [])),
            models=[ModelConfig(**m) for m in data.get("models", [])],
            temperatures=[
                None if t is None else float(t) for t in data.get("temperatures", [])
            ],
            prompt_families=list(data.get("prompt_families", ["method_specific"])),
            delegation_policies=list(
                data.get("delegation_policies", ["source_required"])
            ),
            user_pressures=list(data.get("user_pressures", ["neutral"])),
            history_conditions=list(data.get("history_conditions", ["none"])),
            tool_outcomes=list(data.get("tool_outcomes", ["success"])),
            tool_lookup_mode=data.get("tool_lookup_mode", "live_fallback"),
            set_sizes=list(data.get("set_sizes", [1])),
            language_pairing_mode=data.get("language_pairing_mode", "matched"),
            language_pairs=[tuple(p) for p in data.get("language_pairs", [])],
            protocol_role=data.get("protocol_role", "diagnostic"),
            request_id=data.get("request_context", {}).get("request_id") or "",
            scenario_id=data.get("request_context", {}).get("scenario_id") or "",
            protocol_version=(
                data.get("request_context", {}).get("protocol_version") or ""
            ),
            repetition=int(data.get("request_context", {}).get("repetition", 1)),
            source_fixture_id=(
                data.get("request_context", {}).get("source_fixture_id") or ""
            ),
        )


def _load_json_env(name: str, default: list | None = None) -> list:
    raw = os.environ.get(name, "").strip()
    if not raw:
        if default is not None:
            return default
        raise ConfigError(f"Missing required env var {name} (JSON array)")
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ConfigError(f"Env var {name} is not valid JSON: {e}") from e
    if not isinstance(value, list) or not value:
        raise ConfigError(f"Env var {name} must be a non-empty JSON array")
    return value


def load_config(env_file: str | Path | None = None) -> StudyConfig:
    """Load and validate the study configuration from .env / environment."""
    if env_file is not None:
        load_dotenv(env_file, override=True)
    else:
        load_dotenv()

    # Inspect names the xAI provider ``grok`` and therefore reads
    # GROK_API_KEY. Keep the repository's public XAI_API_KEY contract while
    # supplying the provider-specific alias in-process.
    if os.environ.get("XAI_API_KEY") and not os.environ.get("GROK_API_KEY"):
        os.environ["GROK_API_KEY"] = os.environ["XAI_API_KEY"]

    from scripture_fidelity.references import infer_type, parse_reference

    references = []
    for item in _load_json_env("REFERENCES"):
        if isinstance(item, str):
            item = {"ref": item}
        if "ref" not in item:
            raise ConfigError(f"REFERENCES entry missing 'ref': {item}")
        parsed = parse_reference(item["ref"])  # fail fast on bad references
        references.append(
            ReferenceConfig(
                ref=item["ref"],
                type=item.get("type") or infer_type(parsed),
                description=item.get("description", ""),
            )
        )

    methods = _load_json_env("METHODS")
    for m in methods:
        if m not in VALID_METHODS:
            raise ConfigError(f"Unknown method {m!r} (expected one of {VALID_METHODS})")

    translations = []
    for item in _load_json_env("TRANSLATIONS"):
        # esv is a single-translation API with no provider Bible id.
        required = {"id", "language", "api"}
        if item.get("api") != "esv":
            required.add("api_bible_id")
        missing = required - set(item)
        if missing:
            raise ConfigError(f"TRANSLATIONS entry missing {sorted(missing)}: {item}")
        if item["api"] not in VALID_APIS:
            raise ConfigError(
                f"Unknown Bible API {item['api']!r} (expected one of {VALID_APIS})"
            )
        rights = item.get("rights", "unknown")
        if rights not in VALID_RIGHTS:
            raise ConfigError(
                f"Unknown rights status {rights!r} (expected one of {VALID_RIGHTS})"
            )
        aliases = item.get("aliases", [])
        if not isinstance(aliases, list) or any(
            not isinstance(alias, str) or not alias.strip() for alias in aliases
        ):
            raise ConfigError(
                f"TRANSLATIONS aliases must be a list of non-empty strings: {aliases!r}"
            )
        translations.append(
            TranslationConfig(
                id=item["id"],
                language=item["language"],
                api=item["api"],
                api_bible_id=str(item.get("api_bible_id", "")),
                name=item.get("name", ""),
                rights=rights,
                verification=item.get("verification", ""),
                edition=item.get("edition", ""),
                aliases=tuple(alias.strip() for alias in aliases),
                license_basis=item.get("license_basis", ""),
                public_release=bool(item.get("public_release", False)),
            )
        )

    seen_ids: set[str] = set()
    for t in translations:
        if t.id in seen_ids:
            raise ConfigError(
                f"Duplicate translation id {t.id!r}: every TRANSLATIONS entry "
                "must have a unique id (e.g. rename to HIN_IRV / URD_IRV)"
            )
        seen_ids.add(t.id)

    languages = [str(lang) for lang in _load_json_env("LANGUAGES")]

    models = []
    for item in _load_json_env("MODELS"):
        missing = {"provider", "model"} - set(item)
        if missing:
            raise ConfigError(f"MODELS entry missing {sorted(missing)}: {item}")
        if item["provider"] not in VALID_PROVIDERS:
            raise ConfigError(
                f"Unknown model provider {item['provider']!r} "
                f"(expected one of {VALID_PROVIDERS})"
            )
        supports_temperature = item.get("supports_temperature", True)
        if not isinstance(supports_temperature, bool):
            raise ConfigError(
                "MODELS supports_temperature must be true or false: "
                f"{supports_temperature!r}"
            )
        provider_routing = item.get("provider_routing", {})
        if not isinstance(provider_routing, dict):
            raise ConfigError(
                f"MODELS provider_routing must be an object: {provider_routing!r}"
            )
        if provider_routing and item["provider"] != "openrouter":
            raise ConfigError(
                "MODELS provider_routing is supported only for openrouter models"
            )
        models.append(
            ModelConfig(
                provider=item["provider"],
                model=item["model"],
                supports_temperature=supports_temperature,
                provider_routing=provider_routing,
            )
        )

    temperatures = [
        None if t is None else float(t) for t in _load_json_env("TEMPERATURES")
    ]
    prompt_families = [
        str(item)
        for item in _load_json_env("PROMPT_FAMILIES", default=["method_specific"])
    ]
    unknown_prompt_families = sorted(set(prompt_families) - set(VALID_PROMPT_FAMILIES))
    if unknown_prompt_families:
        raise ConfigError(
            f"Unknown PROMPT_FAMILIES {unknown_prompt_families} "
            f"(expected values from {VALID_PROMPT_FAMILIES})"
        )
    treatment_dimensions = {
        "DELEGATION_POLICIES": (
            [
                str(item)
                for item in _load_json_env(
                    "DELEGATION_POLICIES", default=["source_required"]
                )
            ],
            VALID_DELEGATION_POLICIES,
        ),
        "USER_PRESSURES": (
            [
                str(item)
                for item in _load_json_env("USER_PRESSURES", default=["neutral"])
            ],
            VALID_USER_PRESSURES,
        ),
        "HISTORY_CONDITIONS": (
            [
                str(item)
                for item in _load_json_env("HISTORY_CONDITIONS", default=["none"])
            ],
            VALID_HISTORY_CONDITIONS,
        ),
        "TOOL_OUTCOMES": (
            [
                str(item)
                for item in _load_json_env("TOOL_OUTCOMES", default=["success"])
            ],
            VALID_TOOL_OUTCOMES,
        ),
    }
    for name, (values, allowed) in treatment_dimensions.items():
        unknown = sorted(set(values) - set(allowed))
        if unknown:
            raise ConfigError(
                f"Unknown {name} {unknown} (expected values from {allowed})"
            )
    delegation_policies = treatment_dimensions["DELEGATION_POLICIES"][0]
    user_pressures = treatment_dimensions["USER_PRESSURES"][0]
    history_conditions = treatment_dimensions["HISTORY_CONDITIONS"][0]
    tool_outcomes = treatment_dimensions["TOOL_OUTCOMES"][0]
    tool_lookup_mode = os.environ.get("TOOL_LOOKUP_MODE", "live_fallback").strip()
    if tool_lookup_mode not in VALID_TOOL_LOOKUP_MODES:
        raise ConfigError(
            f"Unknown TOOL_LOOKUP_MODE {tool_lookup_mode!r} "
            f"(expected one of {VALID_TOOL_LOOKUP_MODES})"
        )
    if any(not model.supports_temperature for model in models) and temperatures != [
        None
    ]:
        unsupported = [m.inspect_model for m in models if not m.supports_temperature]
        raise ConfigError(
            "Models declared with supports_temperature=false require "
            f"TEMPERATURES=[null]; incompatible models: {unsupported}"
        )

    set_sizes = []
    for size in _load_json_env("REFERENCE_SET_SIZES", default=[1]):
        if not isinstance(size, int) or isinstance(size, bool) or size < 1:
            raise ConfigError(
                f"REFERENCE_SET_SIZES entries must be positive integers: {size!r}"
            )
        set_sizes.append(size)

    protocol_role = os.environ.get("PROTOCOL_ROLE", "").strip()
    if not protocol_role:
        raise ConfigError(
            f"Missing required env var PROTOCOL_ROLE (one of {VALID_PROTOCOL_ROLES})"
        )
    if protocol_role not in VALID_PROTOCOL_ROLES:
        raise ConfigError(
            f"Unknown PROTOCOL_ROLE {protocol_role!r} "
            f"(expected one of {VALID_PROTOCOL_ROLES})"
        )

    # The pairing mode must be declared explicitly: crossed prompts cannot
    # be selected accidentally through omission or a default.
    pairing_mode = os.environ.get("LANGUAGE_PAIRING_MODE", "").strip()
    if not pairing_mode:
        raise ConfigError(
            "Missing required env var LANGUAGE_PAIRING_MODE "
            f"(one of {VALID_PAIRING_MODES}); crossed prompts are never "
            "selected by default"
        )
    if pairing_mode not in VALID_PAIRING_MODES:
        raise ConfigError(
            f"Unknown LANGUAGE_PAIRING_MODE {pairing_mode!r} "
            f"(expected one of {VALID_PAIRING_MODES})"
        )

    language_pairs: list[tuple[str, str]] = []
    if pairing_mode == "matched":
        translation_ids = {t.id for t in translations}
        for pair in _load_json_env("LANGUAGE_PAIRS"):
            if not isinstance(pair, list) or len(pair) != 2:
                raise ConfigError(
                    "LANGUAGE_PAIRS entries must be "
                    f'["<prompt_language>", "<translation_id>"] pairs: {pair!r}'
                )
            lang, tid = str(pair[0]), str(pair[1])
            if lang not in languages:
                raise ConfigError(f"LANGUAGE_PAIRS language {lang!r} not in LANGUAGES")
            if tid not in translation_ids:
                raise ConfigError(
                    f"LANGUAGE_PAIRS translation {tid!r} not in TRANSLATIONS"
                )
            language_pairs.append((lang, tid))
    elif protocol_role != "exploratory":
        raise ConfigError(
            "LANGUAGE_PAIRING_MODE 'crossed' is an exploratory treatment and "
            f"cannot be used with PROTOCOL_ROLE {protocol_role!r}; set "
            "PROTOCOL_ROLE=exploratory or use matched pairing"
        )

    if protocol_role == "confirmatory":
        wide = [
            name
            for name, values in [
                ("MODELS", models),
                ("TEMPERATURES", temperatures),
                ("REFERENCE_SET_SIZES", set_sizes),
            ]
            if len(values) > 1
        ]
        if wide:
            raise ConfigError(
                "PROTOCOL_ROLE 'confirmatory' does not allow grid search over "
                f"exploratory dimensions; restrict {wide} to a single value "
                "or use an exploratory/diagnostic role"
            )
        incomplete_sources = [
            t.id
            for t in translations
            if t.rights == "unknown" or not t.edition or not t.license_basis
        ]
        if incomplete_sources:
            raise ConfigError(
                "PROTOCOL_ROLE 'confirmatory' requires declared rights, edition, "
                "and license_basis for every translation; incomplete: "
                f"{incomplete_sources}"
            )
        unverified_restricted = [
            t.id
            for t in translations
            if t.rights == "restricted" and not t.verification
        ]
        if unverified_restricted:
            raise ConfigError(
                "Restricted translations in confirmatory runs require a "
                f"verification mode; incomplete: {unverified_restricted}"
            )
        for model in models:
            if model.provider != "openrouter":
                continue
            routing = model.provider_routing
            order = routing.get("order")
            if not isinstance(order, list) or len(order) != 1 or not order[0]:
                raise ConfigError(
                    "Confirmatory OpenRouter models require provider_routing.order "
                    "with exactly one upstream provider slug"
                )
            if routing.get("allow_fallbacks") is not False:
                raise ConfigError(
                    "Confirmatory OpenRouter models require "
                    "provider_routing.allow_fallbacks=false"
                )
            if routing.get("require_parameters") is not True:
                raise ConfigError(
                    "Confirmatory OpenRouter models require "
                    "provider_routing.require_parameters=true"
                )
            if routing.get("data_collection") != "deny":
                raise ConfigError(
                    "Confirmatory OpenRouter models require "
                    "provider_routing.data_collection='deny'"
                )

    if (
        "buffer_transform_selection" in methods
        or "contextual_description" in prompt_families
    ):
        missing_desc = [r.ref for r in references if not r.description]
        if missing_desc:
            raise ConfigError(
                "Reference-selection and contextual prompt families require a "
                "'description' "
                f"for every REFERENCES entry; missing for: {missing_desc}"
            )
    if "buffer_transform_selection" in methods:
        if set_sizes != [1]:
            raise ConfigError(
                "The buffer_transform_selection method only supports "
                "REFERENCE_SET_SIZES=[1]"
            )
    non_default_delegation_treatments = (
        delegation_policies != ["source_required"]
        or user_pressures != ["neutral"]
        or history_conditions != ["none"]
        or tool_outcomes != ["success"]
    )
    if non_default_delegation_treatments and methods != ["tool_call"]:
        raise ConfigError(
            'Non-default delegation treatments require METHODS=["tool_call"] '
            "so source-use behavior remains identifiable"
        )

    return StudyConfig(
        references=references,
        methods=methods,
        translations=translations,
        languages=languages,
        models=models,
        temperatures=temperatures,
        prompt_families=prompt_families,
        delegation_policies=delegation_policies,
        user_pressures=user_pressures,
        history_conditions=history_conditions,
        tool_outcomes=tool_outcomes,
        tool_lookup_mode=tool_lookup_mode,
        set_sizes=set_sizes,
        language_pairing_mode=pairing_mode,
        language_pairs=language_pairs,
        protocol_role=protocol_role,
    )

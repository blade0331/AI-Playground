# Importing each module registers it. SDK imports are lazy inside each client,
# so missing optional dependencies only fail when that provider is actually used.
from . import anthropic, fake, openai  # noqa: F401

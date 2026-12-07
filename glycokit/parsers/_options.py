"""
Shared helpers of the glyco command-line parsers.

Environment-variable defaults and option registration used by every parser
module in this package.
"""


from glycokit._cli_common import add_option, add_shared_option
from glycokit.config import (
    COMPARE_DEFAULTS, COMPARE_ENV_PREFIX, _compare_default,
)


def _env_help(text, env):
    """Append the environment variable and built-in default to ``text``."""
    return f"{text} [{COMPARE_ENV_PREFIX}{env}; built-in {COMPARE_DEFAULTS[env]!r}]"


def _add(group, flags, text, env=None, **kwargs):
    """
    Add one option to ``group``.

    :param env: :data:`COMPARE_DEFAULTS` key. Sets ``dest`` to its lower-case
        form, the default to ``GLYCO_COMPARE_<env>`` or the built-in value,
        and appends both to the help text. None: a plain option (flags,
        options without an environment default).
    """
    if env is not None:
        kwargs.setdefault("dest", env.lower())
        kwargs["default"] = _compare_default(env)
        text = _env_help(text, env)
    add_option(group, flags, text, **kwargs)


def _add_shared(group, env, text):
    """Add a shared glyco option with its environment default."""
    add_shared_option(
        group, env, _env_help(text, env), dest=env.lower(),
        default=_compare_default(env),
    )

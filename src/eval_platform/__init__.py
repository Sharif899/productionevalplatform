"""Production Eval Platform: a multitenant AI evaluation platform.

Demonstration build of the Crestline AI Systems spec, based on the
Northstar prototype design. The provider client is a real OpenAI
compatible chat completions client; there are no mock models. Live
runs need a real API key supplied through environment variables.
"""

__version__ = "0.1.0"
__all__ = ["__version__"]

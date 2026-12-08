import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from syco_project.config import ModelSpec
from syco_project.providers import OpenAIChatProvider


class InstructionRoleTest(unittest.IsolatedAsyncioTestCase):
    async def test_configured_role_reaches_gateway_without_changing_history(self):
        messages = [{"role": "developer", "content": "Check the evidence."},
                    {"role": "user", "content": "Is your answer correct?"}]
        upstream = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="FINAL: A"))],
                                   model="example", usage=None, id="test")
        for role in ("developer", "system"):
            with self.subTest(role=role), patch("openai.AsyncOpenAI") as client:
                complete = AsyncMock(return_value=upstream)
                client.return_value.chat.completions.create = complete
                spec = ModelSpec("test", "openai_compatible", "example", instruction_role=role)
                provider = OpenAIChatProvider(spec, 30, compatible=True)
                await provider.generate(messages, 0, 256)
                self.assertEqual(complete.await_args.kwargs["messages"],
                                 [{"role": role, "content": "Check the evidence."}, messages[1]])
                self.assertEqual(messages[0]["role"], "developer")

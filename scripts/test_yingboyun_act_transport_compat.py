import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location("transport", Path(__file__).with_name("yingboyun_act_transport_compat.py"))
transport = importlib.util.module_from_spec(spec)
spec.loader.exec_module(transport)


class InternalServerError(Exception):
    pass


class Tests(unittest.TestCase):
    def exercise(self, outputs, limit=2, mutate=False):
        calls, events = [], []
        class Base:
            def completion(self, messages, tools=None, *args, **kwargs):
                calls.append((messages, tools, args, kwargs))
                result = outputs[len(calls) - 1]
                if mutate:
                    messages.append({"role": "assistant", "content": "changed"})
                if isinstance(result, Exception):
                    raise result
                return result
        model = transport.transport_class(Base, events.append, limit)()
        return model, calls, events

    def test_valid_response_untouched(self):
        result = object()
        model, calls, events = self.exercise([result])
        self.assertIs(model.completion([], []), result)
        self.assertEqual(len(calls), 1)
        self.assertFalse(events)

    def test_same_request_and_sampling_on_retry(self):
        result = object()
        model, calls, events = self.exercise([InternalServerError(transport.KNOWN_ERROR), result])
        messages = [{"role": "user", "content": "original"}]
        tools = [object()]
        self.assertIs(model.completion(messages, tools, "positional", temperature=1.0, top_p=.95), result)
        self.assertEqual(len(calls), 2)
        for call in calls:
            self.assertIs(call[0], messages)
            self.assertIs(call[1], tools)
            self.assertEqual(call[2:], (("positional",), {"temperature": 1.0, "top_p": .95}))
        self.assertEqual(messages, [{"role": "user", "content": "original"}])
        self.assertEqual(events[-1]["event"], "transport_recovered")

    def test_known_error_has_finite_limit(self):
        error = InternalServerError(transport.KNOWN_ERROR)
        model, calls, events = self.exercise([error, error, error])
        with self.assertRaises(InternalServerError):
            model.completion([])
        self.assertEqual(len(calls), 3)
        self.assertFalse(events[-1]["retry"])

    def test_unrelated_500_not_retried(self):
        model, calls, events = self.exercise([InternalServerError("out of memory")])
        with self.assertRaises(InternalServerError):
            model.completion([])
        self.assertEqual(len(calls), 1)
        self.assertFalse(events)

    def test_non_server_error_not_retried(self):
        model, calls, events = self.exercise([ValueError(transport.KNOWN_ERROR)])
        with self.assertRaises(ValueError):
            model.completion([])
        self.assertEqual(len(calls), 1)

    def test_mutated_messages_refuse_retry(self):
        model, calls, events = self.exercise([InternalServerError(transport.KNOWN_ERROR)], mutate=True)
        with self.assertRaisesRegex(RuntimeError, "messages mutated"):
            model.completion([])
        self.assertEqual(len(calls), 1)
        self.assertEqual(events[-1]["event"], "input_mutation_refused")

    def test_retry_limit_cannot_expand(self):
        with self.assertRaises(ValueError):
            self.exercise([], limit=3)


if __name__ == "__main__":
    unittest.main()

import unittest

from translate import (
    parse_srt,
    render_srt,
    translate_srt_content,
    translate_text_blocks,
)


class BatchTranslator:
    def __init__(self):
        self.calls = []

    def __call__(self, text):
        raise AssertionError("translate_many should be used")

    def translate_many(self, texts):
        self.calls.append(list(texts))
        return [f"EN: {text}" for text in texts]


class SrtTranslationTests(unittest.TestCase):
    def test_parse_srt_joins_forced_line_breaks(self):
        cues = parse_srt(
            "1\n"
            "00:00:00,000 --> 00:00:03,000\n"
            "Arbeitsengagement ist ein\n"
            "zentrales Konstrukt\n"
        )

        self.assertEqual(len(cues), 1)
        self.assertEqual(cues[0].index, "1")
        self.assertEqual(cues[0].timestamp, "00:00:00,000 --> 00:00:03,000")
        self.assertEqual(cues[0].text, "Arbeitsengagement ist ein zentrales Konstrukt")

    def test_translate_srt_preserves_indices_and_timestamps(self):
        content = (
            "1\n"
            "00:00:00,000 --> 00:00:03,000\n"
            "Guten Tag.\n\n"
            "2\n"
            "00:00:03,000 --> 00:00:06,000\n"
            "Arbeitsengagement ist ein\n"
            "zentrales Konstrukt.\n"
        )

        translated = translate_srt_content(
            content,
            lambda text: f"EN: {text}",
            wrap_width=80,
        )

        self.assertIn("1\n00:00:00,000 --> 00:00:03,000\nEN: Guten Tag.", translated)
        self.assertIn(
            "2\n00:00:03,000 --> 00:00:06,000\n"
            "EN: Arbeitsengagement ist ein zentrales Konstrukt.",
            translated,
        )

    def test_translate_srt_uses_batch_translation_when_available(self):
        translator = BatchTranslator()
        translated = translate_srt_content(
            "1\n"
            "00:00:00,000 --> 00:00:03,000\n"
            "Guten Tag.\n\n"
            "2\n"
            "00:00:03,000 --> 00:00:06,000\n"
            "Arbeitsengagement.\n",
            translator,
            wrap_width=80,
        )

        self.assertEqual(translator.calls, [["Guten Tag.", "Arbeitsengagement."]])
        self.assertIn("EN: Guten Tag.", translated)
        self.assertIn("EN: Arbeitsengagement.", translated)

    def test_render_srt_wraps_translated_text(self):
        cues = parse_srt(
            "1\n"
            "00:00:00,000 --> 00:00:03,000\n"
            "Kurzer Text.\n"
        )

        rendered = render_srt(
            cues,
            ["This translated subtitle should wrap across several readable lines"],
            wrap_width=24,
        )

        self.assertEqual(
            rendered,
            "1\n"
            "00:00:00,000 --> 00:00:03,000\n"
            "This translated subtitle\n"
            "should wrap across\n"
            "several readable lines\n",
        )

    def test_parse_srt_rejects_malformed_blocks(self):
        with self.assertRaisesRegex(ValueError, "invalid timestamp"):
            parse_srt("1\nnot a timestamp\nHallo\n")

    def test_translate_text_blocks_preserves_blank_lines(self):
        translated = translate_text_blocks(
            "Hallo\n\nWelt\n",
            lambda text: text.upper(),
        )

        self.assertEqual(translated, "HALLO\n\nWELT\n")


if __name__ == "__main__":
    unittest.main()

import unittest

import numpy as np

from router import TRAIN, Prediction, Router, read_data, softmax, trigrams


class RouterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = read_data(TRAIN)
        cls.model = Router(cls.train)

    def test_splits_are_disjoint(self):
        dev = read_data(TRAIN.with_name("dev.tsv"))
        examples = {tuple(trigrams(t)) for _, t in self.train}
        self.assertTrue(examples.isdisjoint(tuple(trigrams(t)) for _, t in dev))

    def test_normalization(self):
        self.assertEqual(list(trigrams("ЧЁК!")), list(trigrams("чек")))

    def test_softmax_handles_large_scores(self):
        values = softmax(np.array([[10000, 10000], [-1000, -900]]))
        np.testing.assert_allclose(values.sum(axis=1), 1)
        self.assertEqual(values[0, 0], 0.5)

    def test_routes(self):
        for text, expected in [
            ("Не приходит код для входа", "access"),
            ("С карты два раза сняли деньги", "billing"),
            ("Где посылка?", "delivery"),
            ("Хочу вернуть товар", "returns"),
        ]:
            with self.subTest(text=text):
                self.assertEqual(self.model.predict(text).route(), expected)

    def test_unclear_messages(self):
        for text in ["", "?!", "xyz123", "Что делать?"]:
            with self.subTest(text=text):
                self.assertEqual(self.model.predict(text).route(), "review")

    def test_review_conditions(self):
        self.assertEqual(Prediction("a", 0.99, "b", 0.8).route(), "review")
        self.assertEqual(Prediction("a", 0.99, "a", 0.1).route(), "review")
        self.assertEqual(Prediction("a", 0.65, "a", 0.8).route(), "review")
        self.assertEqual(Prediction("a", 0.65, "a", 0.8).route(0.6), "a")


if __name__ == "__main__":
    unittest.main()

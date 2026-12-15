import unittest  # noqa: D100


class TestHello(unittest.TestCase):  # noqa: D101
    def test_hello(self):  # noqa: D102
        self.assertEqual("Hello, World!", "Hello, World!")


if __name__ == '__main__':
    unittest.main()

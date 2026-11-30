class Run:

    def test_v1(self, param_1: str):
        reversed_word: str = ""
        for word in range(0, len(param_1)):
            wanted_index: int = (len(param_1) - 1) - word
            reversed_word += param_1[wanted_index]
        return reversed_word


if __name__ == "__main__":
    reversed_str: str = Run().test_v1("madam_1")
    print("This is our reversed string:", reversed_str)

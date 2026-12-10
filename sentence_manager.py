
import re


class SentenceManager:
    def __init__(self):
        self.sentence = ""
        self.current_word = ""

    def add_letter(self, letter):
        """Add a recognized ASL letter to the current word."""

        if not isinstance(letter, str):
            return False

        letter = letter.strip()

        if len(letter) != 1 or not letter.isalpha():
            return False

        self.current_word += letter.upper()
        return True

    def add_space(self):
        """Finish the current word."""

        if not self.current_word:
            return False

        if self.sentence:
            self.sentence += " "

        self.sentence += self.current_word
        self.current_word = ""

        return True

    def delete_last(self):
        """Delete the last character."""

        if self.current_word:
            self.current_word = self.current_word[:-1]

        elif self.sentence:
            self.sentence = self.sentence[:-1].rstrip()

        return True

    def clear(self):
        """Clear the complete sentence."""

        self.sentence = ""
        self.current_word = ""

    def get_text(self):
        """Return complete text with correct spacing."""

        if self.sentence and self.current_word:
            return self.sentence + " " + self.current_word

        return (self.sentence + self.current_word).strip()

    def get_display_text(self):
        """Return text for live display."""

        return self.get_text()

    def get_formatted_sentence(self):
        """Apply capitalization, spacing and punctuation."""

        text = self.get_text()

        if not text:
            return ""

        text = re.sub(r"\s+", " ", text).strip()
        text = text.lower()
        text = text[0].upper() + text[1:]

        if text[-1] not in ".!?":
            text += "."

        return text

    def get_word_count(self):
        """Return the number of words."""

        return len(self.get_text().split())

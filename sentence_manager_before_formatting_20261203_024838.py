
class SentenceManager:
    def __init__(self):
        self.sentence = ""
        self.current_word = ""

    def add_letter(self, letter):
        """Add a recognized ASL letter to the current word."""
        if not letter or len(letter) != 1:
            return False

        if not letter.isalpha():
            return False

        self.current_word += letter.upper()
        return True

    def add_space(self):
        """Finish the current word and add a space."""
        if self.current_word:
            self.sentence += self.current_word + " "
            self.current_word = ""
            return True

        return False

    def delete_last(self):
        """Delete the last character."""
        if self.current_word:
            self.current_word = self.current_word[:-1]

        elif self.sentence:
            self.sentence = self.sentence.rstrip()
            if self.sentence:
                self.sentence = self.sentence[:-1]

        return True

    def clear(self):
        """Clear the complete sentence."""
        self.sentence = ""
        self.current_word = ""

    def get_text(self):
        """Return the complete text."""
        return (self.sentence + self.current_word).strip()

    def get_display_text(self):
        """Return text with a visible separation after completed words."""
        return self.sentence + self.current_word

    def get_formatted_sentence(self):
        """Format the final sentence."""
        text = self.get_text()

        if not text:
            return ""

        text = " ".join(text.split())
        return text[0].upper() + text[1:]

    def get_word_count(self):
        """Return the number of completed and current words."""
        return len(self.get_text().split())

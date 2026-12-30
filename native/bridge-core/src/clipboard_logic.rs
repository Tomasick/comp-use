//! OS-independent clipboard paste heuristics shared across desktop bridges.

pub const CLIPBOARD_PASTE_MIN_CHARS: usize = 20;

pub fn should_use_clipboard_paste(text: &str, delay_ms: u64) -> bool {
    if delay_ms > 0 || text.chars().count() < CLIPBOARD_PASTE_MIN_CHARS {
        return false;
    }
    !text.chars().any(|c| c.is_control() && c != '\n' && c != '\t')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn should_use_clipboard_paste_respects_length_delay_and_control_chars() {
        assert!(!should_use_clipboard_paste("short text", 0));
        assert!(!should_use_clipboard_paste("1234567890123456789", 0));
        assert!(should_use_clipboard_paste("12345678901234567890", 0));
        assert!(should_use_clipboard_paste("Привет, это длинная русская строка!", 0));
        assert!(!should_use_clipboard_paste("12345678901234567890", 5));
        assert!(should_use_clipboard_paste("первая строка\nвторая длинная строка", 0));
        assert!(should_use_clipboard_paste("первая\tвторая длинная строка", 0));
        assert!(!should_use_clipboard_paste("text with carriage\rreturn here!!", 0));
        assert!(!should_use_clipboard_paste("text with null\0byte padding here", 0));
        assert!(!should_use_clipboard_paste("text with escape\x1bsequence padding", 0));
    }
}

use ::datafusion::sql::sqlparser::{
    dialect::GenericDialect,
    tokenizer::{Token, Tokenizer},
};

/// The complete statements of `text`, those that end with a semicolon, and the
/// rest. Semicolons in strings, names and comments do not count. The rest is
/// empty when it has only spaces and comments.
pub fn split_statements(text: &str) -> (Vec<String>, String) {
    // The tokenizer counts lines, and characters within them.
    let lines: Vec<usize> = std::iter::once(0)
        .chain(text.match_indices('\n').map(|(at, _)| at + 1))
        .collect();
    let offset = |line: u64, column: u64| {
        let start = lines[line as usize - 1];
        let mut characters = text[start..].char_indices();
        (characters.nth(column as usize - 1)).map_or(text.len(), |(at, _)| start + at)
    };
    let mut tokens = Vec::new();
    // An error is an open string or comment, or text the parser will refuse.
    let whole = Tokenizer::new(&GenericDialect {}, text)
        .tokenize_with_location_into_buf(&mut tokens)
        .is_ok();
    let mut statements = Vec::new();
    let (mut start, mut empty) = (0, true);
    for token in tokens {
        match token.token {
            Token::SemiColon => {
                let at = offset(token.span.start.line, token.span.start.column);
                if !empty {
                    statements.push(text[start..at].trim().to_owned());
                }
                (start, empty) = (at + 1, true);
            }
            Token::Whitespace(_) => {}
            _ => empty = false,
        }
    }
    let rest = match whole && empty {
        true => String::new(),
        false => text[start..].trim().to_owned(),
    };
    (statements, rest)
}

#[cfg(test)]
mod tests {
    use super::split_statements;

    fn check(text: &str, statements: &[&str], rest: &str) {
        let (found, left) = split_statements(text);
        assert_eq!(found, statements, "{text}");
        assert_eq!(left, rest, "{text}");
    }

    #[test]
    fn splits() {
        check("", &[], "");
        check("SELECT 1", &[], "SELECT 1");
        check("SELECT 1; SELECT 2;\n", &["SELECT 1", "SELECT 2"], "");
        check(";; SELECT 1 ;", &["SELECT 1"], "");
        check("SELECT ';' AS \";\"; x", &["SELECT ';' AS \";\""], "x");
        check("SELECT 'it''s; ok';", &["SELECT 'it''s; ok'"], "");
        check("SELECT $$ a;b $$;", &["SELECT $$ a;b $$"], "");
        check(
            "SELECT '中;文', 2;\nSELECT 3;",
            &["SELECT '中;文', 2", "SELECT 3"],
            "",
        );
    }

    #[test]
    fn comments() {
        check("-- a; b\nSELECT 1; -- c; d", &["-- a; b\nSELECT 1"], "");
        check(
            "/* a; /* b; */ */ SELECT 1;",
            &["/* a; /* b; */ */ SELECT 1"],
            "",
        );
    }

    #[test]
    fn open_text_is_the_rest() {
        check("SELECT 1; SELECT 'a;", &["SELECT 1"], "SELECT 'a;");
        check("SELECT 1; /* a;", &["SELECT 1"], "/* a;");
    }
}

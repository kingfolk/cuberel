use ::datafusion::{
    common::not_impl_err,
    error::Result,
    execution::session_state::SessionState,
    logical_expr::{DdlStatement, LogicalPlan},
    sql::{
        parser::{CopyToSource, Statement},
        planner::object_name_to_table_reference,
        sqlparser::{
            ast::{self, ColumnOption, Ident, TableFactor, Visit, Visitor},
            dialect::GenericDialect,
            tokenizer::{Token, Tokenizer},
        },
    },
};
use std::{mem, ops::ControlFlow};

/// Refuse what DataFusion would accept and ignore: the rows would be wrong, or
/// a promise about them not kept.
pub(super) fn refuse_ignored(statement: &Statement) -> Result<()> {
    let found = match statement {
        Statement::Statement(statement) => statement.visit(&mut Ignored),
        Statement::CopyTo(copy) => match &copy.source {
            CopyToSource::Query(query) => query.visit(&mut Ignored),
            CopyToSource::Relation(_) => return Ok(()),
        },
        Statement::Explain(explain) => return refuse_ignored(&explain.statement),
        _ => return Ok(()),
    };
    match found {
        ControlFlow::Continue(()) => Ok(()),
        ControlFlow::Break(what) => not_impl_err!("{what}"),
    }
}

/// The plan of `statement`. DataFusion looks up everything that it names, which
/// would be the view that it creates, too: this may not exist, not work any
/// more, or be what is looked up just now.
pub(super) async fn plan(state: &SessionState, mut statement: Statement) -> Result<LogicalPlan> {
    let mut created = None;
    if let Statement::Statement(inner) = &mut statement
        && matches!(**inner, ast::Statement::CreateView(_))
    {
        let definition = inner.to_string();
        if let ast::Statement::CreateView(view) = &mut **inner {
            let nowhere = ["", "", ""].map(Ident::new).to_vec();
            let name = mem::replace(&mut view.name, nowhere.into());
            created = Some((name, definition));
        }
    }
    let mut plan = state.statement_to_plan(statement).await?;
    if let LogicalPlan::Ddl(DdlStatement::CreateView(view)) = &mut plan
        && let Some((name, definition)) = created
    {
        let normalize = state.config_options().sql_parser.enable_ident_normalization;
        view.name = object_name_to_table_reference(name, normalize)?;
        view.definition = Some(definition);
    }
    Ok(plan)
}

/// The `ALTER TABLE` that `statement` is.
pub(super) fn alters(statement: &Statement) -> Option<&ast::AlterTable> {
    match statement {
        Statement::Statement(statement) => match statement.as_ref() {
            ast::Statement::AlterTable(alter) => Some(alter),
            _ => None,
        },
        _ => None,
    }
}

/// The text of the DEFAULT of each column that `statement` declares.
pub(super) fn defaults(statement: &Statement) -> Vec<Option<String>> {
    match statement {
        Statement::Statement(statement) => match statement.as_ref() {
            ast::Statement::CreateTable(create) => create
                .columns
                .iter()
                .map(super::store::default_text)
                .collect(),
            _ => Vec::new(),
        },
        _ => Vec::new(),
    }
}

struct Ignored;

impl Visitor for Ignored {
    type Break = String;

    fn pre_visit_table_factor(&mut self, factor: &TableFactor) -> ControlFlow<String> {
        match factor {
            TableFactor::Table {
                sample: Some(_), ..
            } => ControlFlow::Break("TABLESAMPLE".into()),
            _ => ControlFlow::Continue(()),
        }
    }

    fn pre_visit_statement(&mut self, statement: &ast::Statement) -> ControlFlow<String> {
        let ast::Statement::CreateTable(create) = statement else {
            return ControlFlow::Continue(());
        };
        if let Some(constraint) = create.constraints.first() {
            return ControlFlow::Break(format!("{constraint} would not be checked, so it"));
        }
        for column in &create.columns {
            for option in &column.options {
                let option = &option.option;
                let kept = match option {
                    ColumnOption::Null | ColumnOption::Default(_) | ColumnOption::Comment(_) => {
                        true
                    }
                    // The rows of a query are not checked.
                    ColumnOption::NotNull => create.query.is_none(),
                    _ => false,
                };
                if !kept {
                    return ControlFlow::Break(format!(
                        "{option} of column {} would have no effect, so it",
                        column.name
                    ));
                }
            }
        }
        ControlFlow::Continue(())
    }
}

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

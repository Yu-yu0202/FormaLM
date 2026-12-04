use rand::RngExt;
use rand::rngs::StdRng;

pub const LOGIC: i64 = 3;
pub const FALSE: i64 = 4;
pub const TRUE: i64 = 5;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogicOp {
    And,
    Or,
    Xor,
}

impl LogicOp {
    pub const fn token(self) -> i64 {
        match self {
            Self::And => 6,
            Self::Or => 7,
            Self::Xor => 8,
        }
    }

    pub const fn apply(self, lhs: bool, rhs: bool) -> bool {
        match self {
            Self::And => lhs & rhs,
            Self::Or => lhs | rhs,
            Self::Xor => lhs ^ rhs,
        }
    }

    pub fn random(rng: &mut StdRng) -> Self {
        match rng.random_range(0..3) {
            0 => Self::And,
            1 => Self::Or,
            2 => Self::Xor,
            _ => unreachable!(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LogicExpr {
    Literal(bool),
    Binary {
        op: LogicOp,
        lhs: Box<LogicExpr>,
        rhs: Box<LogicExpr>,
    },
}

impl LogicExpr {
    pub fn binary(op: LogicOp, lhs: Self, rhs: Self) -> Self {
        Self::Binary {
            op,
            lhs: Box::new(lhs),
            rhs: Box::new(rhs),
        }
    }

    pub fn evaluate(&self) -> bool {
        match self {
            Self::Literal(value) => *value,

            Self::Binary { op, lhs, rhs } => op.apply(lhs.evaluate(), rhs.evaluate()),
        }
    }

    pub fn write_tokens(&self, tokens: &mut Vec<i64>) {
        match self {
            Self::Literal(value) => {
                tokens.push(if *value { TRUE } else { FALSE });
            }

            Self::Binary { op, lhs, rhs } => {
                lhs.write_tokens(tokens);
                rhs.write_tokens(tokens);
                tokens.push(op.token());
            }
        }
    }

    pub fn to_tokens(&self) -> Vec<i64> {
        let mut tokens = vec![LOGIC];

        self.write_tokens(&mut tokens);

        tokens
    }

    pub fn contains_operator_edge(&self, parent: LogicOp, child: LogicOp) -> bool {
        match self {
            Self::Literal(_) => false,

            Self::Binary { op, lhs, rhs } => {
                let is_child = |expr: &Self| {
                    matches!(
                        expr,
                        Self::Binary { op, .. } if *op == child
                    )
                };

                (*op == parent && (is_child(lhs) || is_child(rhs)))
                    || lhs.contains_operator_edge(parent, child)
                    || rhs.contains_operator_edge(parent, child)
            }
        }
    }

    pub fn random(operands: usize, rng: &mut StdRng) -> Self {
        assert!(operands > 0);

        if operands == 1 {
            return Self::Literal(rng.random_range(0..2) == 1);
        }

        let lhs_count = rng.random_range(1..operands);
        let rhs_count = operands - lhs_count;

        let lhs = Self::random(lhs_count, rng);
        let rhs = Self::random(rhs_count, rng);

        Self::binary(LogicOp::random(rng), lhs, rhs)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogicSplit {
    Train,
    HeldOut,
    All,
}

impl LogicSplit {
    pub fn accepts(self, expr: &LogicExpr) -> bool {
        let held_out = expr.contains_operator_edge(LogicOp::Xor, LogicOp::And);

        match self {
            Self::Train => !held_out,
            Self::HeldOut => held_out,
            Self::All => true,
        }
    }
}

pub fn sample_expression_with_target(
    operands: usize,
    split: LogicSplit,
    target: bool,
    rng: &mut StdRng,
) -> LogicExpr {
    assert!((2..=16).contains(&operands));

    assert!(
        split != LogicSplit::HeldOut || operands >= 3,
        "HeldOut requires at least two operators",
    );

    for _ in 0..10_000 {
        let expr = LogicExpr::random(operands, rng);

        if split.accepts(&expr) && expr.evaluate() == target {
            return expr;
        }
    }

    panic!(
        "Failed to generate logic expression: \
         operands={operands}, split={split:?}, target={target}",
    );
}

pub fn sample_expression(operands: usize, split: LogicSplit, rng: &mut StdRng) -> LogicExpr {
    let target = rng.random_range(0..2) == 1;

    sample_expression_with_target(operands, split, target, rng)
}

#[cfg(test)]
mod tests {
    use super::*;
    use LogicExpr::Literal;
    use LogicOp::{And, Or, Xor};
    use rand::SeedableRng;

    #[test]
    fn truth_table() {
        for (a, b, expected) in [
            (false, false, [false, false, false]),
            (false, true, [false, true, true]),
            (true, false, [false, true, true]),
            (true, true, [true, true, false]),
        ] {
            assert_eq!([And.apply(a, b), Or.apply(a, b), Xor.apply(a, b)], expected,);
        }
    }

    #[test]
    fn expression_evaluation() {
        // (true XOR false) AND true
        let expr = LogicExpr::binary(
            And,
            LogicExpr::binary(Xor, Literal(true), Literal(false)),
            Literal(true),
        );

        assert!(expr.evaluate());

        assert_eq!(expr.to_tokens(), vec![LOGIC, TRUE, FALSE, 8, TRUE, 6],);
    }

    #[test]
    fn operator_edge_detection() {
        // (true AND true) XOR false
        let expr = LogicExpr::binary(
            Xor,
            LogicExpr::binary(And, Literal(true), Literal(true)),
            Literal(false),
        );

        assert!(expr.evaluate());

        assert!(expr.contains_operator_edge(Xor, And));
        assert!(!expr.contains_operator_edge(And, Xor));
        assert!(!expr.contains_operator_edge(Xor, Or));
    }

    #[test]
    fn random_expression_shape() {
        let mut rng = StdRng::seed_from_u64(42);

        for operands in 2..=16 {
            for _ in 0..100 {
                let expr = LogicExpr::random(operands, &mut rng);

                let tokens = expr.to_tokens();

                assert_eq!(tokens[0], LOGIC);
                assert_eq!(tokens.len(), operands * 2);

                let literals = tokens
                    .iter()
                    .filter(|&&t| matches!(t, TRUE | FALSE))
                    .count();

                let operators = tokens.iter().filter(|&&t| matches!(t, 6..=8)).count();

                assert_eq!(literals, operands);
                assert_eq!(operators, operands - 1);
            }
        }
    }

    #[test]
    fn expression_split_correctness() {
        let mut rng = StdRng::seed_from_u64(42);

        for operands in [3, 4, 6, 8, 16] {
            for split in [LogicSplit::Train, LogicSplit::HeldOut] {
                for target in [false, true] {
                    for _ in 0..100 {
                        let expr = sample_expression_with_target(operands, split, target, &mut rng);

                        let held_out = expr.contains_operator_edge(LogicOp::Xor, LogicOp::And);

                        assert_eq!(held_out, split == LogicSplit::HeldOut,);

                        assert_eq!(expr.evaluate(), target);
                    }
                }
            }
        }
    }

    #[test]
    fn expression_reproducibility() {
        let mut a = StdRng::seed_from_u64(42);
        let mut b = StdRng::seed_from_u64(42);

        for _ in 0..100 {
            let lhs = sample_expression(6, LogicSplit::Train, &mut a);

            let rhs = sample_expression(6, LogicSplit::Train, &mut b);

            assert_eq!(lhs, rhs);
        }
    }

    #[test]
    #[should_panic(expected = "HeldOut requires")]
    fn invalid_held_out_size() {
        let mut rng = StdRng::seed_from_u64(42);

        sample_expression(2, LogicSplit::HeldOut, &mut rng);
    }
}

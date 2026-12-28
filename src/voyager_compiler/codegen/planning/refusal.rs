/// Why a kernel, or one tile of it, has no plan. A rule's text stands where
/// the rule is checked.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Refusal {
    pub kind: RefusalKind,
    pub reason: String,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum RefusalKind {
    /// The hardware cannot do it.
    Limit,
    /// The buffers of a tile do not fit.
    Room,
    /// The hardware could, the compiler does not yet.
    Unbuilt,
    /// The kernel itself is wrong: an error, not an answer.
    Invalid,
}
impl RefusalKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Limit => "hardware_limit",
            Self::Room => "no_room",
            Self::Unbuilt => "not_built",
            Self::Invalid => "invalid_input",
        }
    }
}
impl Refusal {
    pub fn limit(reason: impl Into<String>) -> Self {
        Self::new(RefusalKind::Limit, reason)
    }
    pub fn room(reason: impl Into<String>) -> Self {
        Self::new(RefusalKind::Room, reason)
    }
    pub fn unbuilt(reason: impl Into<String>) -> Self {
        Self::new(RefusalKind::Unbuilt, reason)
    }
    pub fn invalid(reason: impl Into<String>) -> Self {
        Self::new(RefusalKind::Invalid, reason)
    }
    /// This refusal, told as the reason of another.
    pub fn under(self, what: &str) -> Self {
        Self::new(self.kind, format!("{what}: {}", self.reason))
    }
    fn new(kind: RefusalKind, reason: impl Into<String>) -> Self {
        Self {
            kind,
            reason: reason.into(),
        }
    }
}

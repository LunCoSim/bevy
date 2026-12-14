//! Lengths that combine units, as CSS `calc()`, `min()`, `max()` and `clamp()` do.
//!
//! A [`CalcLength`] is a small copyable handle to an immutable [`CalcExpression`], so [`Val`]
//! stays `Copy`. Equal expressions share one handle. Layout resolves the expression against the
//! node's percentage basis while Taffy computes the tree, so `calc(100% - 20px)` follows its
//! parent's size like a browser does.

use alloc::{boxed::Box, sync::Arc, vec::Vec};
use bevy_ecs::entity::{Entity, EntityHashMap};
use bevy_math::Vec2;
use bevy_platform::{
    collections::HashMap,
    sync::{LazyLock, RwLock},
};
use bevy_reflect::Reflect;
use bevy_text::{EmSize, RemSize};
use thiserror::Error;

use crate::{LayoutContext, Val};

/// A length computed from other lengths.
///
/// Leaves are [`Val`]s of any unit except [`Val::Auto`]; a leaf may itself be a [`Val::Calc`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
pub enum CalcExpression {
    /// One length.
    Length(Val),
    /// The sum of the terms.
    Sum(Vec<CalcExpression>),
    /// A term multiplied by a number.
    Scaled(Box<CalcExpression>, f32),
    /// The smallest of the terms.
    Min(Vec<CalcExpression>),
    /// The largest of the terms.
    Max(Vec<CalcExpression>),
    /// `clamp(min, value, max)`: `max(min, min(value, max))`, as in CSS.
    Clamp(Box<[CalcExpression; 3]>),
}

/// Why an expression is not a length.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum CalcError {
    #[error("`auto` is not a length inside a calculation")]
    Auto,
    #[error("a sum, `min()` or `max()` needs at least one term")]
    Empty,
    #[error("too many distinct calculations")]
    Exhausted,
}

/// A handle to an interned [`CalcExpression`]; see the [module docs](self).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Reflect)]
#[reflect(opaque)]
#[reflect(Debug, PartialEq, Hash, Clone)]
pub struct CalcLength(u32);

/// What a length resolves against besides its percentage basis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CalcContext {
    /// Physical pixels per logical pixel.
    pub scale_factor: f32,
    /// The viewport in physical pixels, for `vw`, `vh`, `vmin` and `vmax`.
    pub physical_size: Vec2,
    /// The node's font size in logical pixels, for `em`.
    pub em_size: f32,
    /// The root font size in logical pixels, for `rem`.
    pub rem_size: f32,
}

#[derive(Default)]
struct Interner {
    expressions: Vec<Arc<CalcExpression>>,
    ids: HashMap<Vec<u32>, u32>,
}

static INTERNER: LazyLock<RwLock<Interner>> = LazyLock::new(Default::default);

impl CalcLength {
    /// Interns `expression`, returning the handle every equal expression shares.
    pub fn new(expression: CalcExpression) -> Result<Self, CalcError> {
        let mut key = Vec::new();
        expression.write_key(&mut key)?;
        if let Some(id) = INTERNER.read().unwrap().ids.get(&key) {
            return Ok(Self(*id));
        }
        let mut interner = INTERNER.write().unwrap();
        if let Some(id) = interner.ids.get(&key) {
            return Ok(Self(*id));
        }
        let id = u32::try_from(interner.expressions.len()).map_err(|_| CalcError::Exhausted)?;
        interner.expressions.push(Arc::new(expression));
        interner.ids.insert(key, id);
        Ok(Self(id))
    }

    /// This length multiplied by `factor`.
    pub fn scaled(self, factor: f32) -> Self {
        Self::new(CalcExpression::Scaled(
            Box::new(CalcExpression::Length(Val::Calc(self))),
            factor,
        ))
        .expect("a scaled calculation is valid while its handle space lasts")
    }

    /// The expression this handle refers to.
    pub fn expression(self) -> Arc<CalcExpression> {
        // Handles are only made by `new`, so the index is always present.
        INTERNER.read().unwrap().expressions[self.0 as usize].clone()
    }

    /// The length in physical pixels, with percentages taken of `physical_basis`.
    pub fn resolve(self, physical_basis: f32, context: &CalcContext) -> f32 {
        self.expression().resolve(physical_basis, context)
    }
}

impl CalcExpression {
    /// The length in physical pixels, with percentages taken of `physical_basis`.
    pub fn resolve(&self, physical_basis: f32, context: &CalcContext) -> f32 {
        match self {
            Self::Length(Val::Calc(inner)) => inner.resolve(physical_basis, context),
            Self::Length(val) => val
                .resolve(
                    context.scale_factor,
                    physical_basis,
                    context.physical_size,
                    EmSize(context.em_size),
                    RemSize(context.rem_size),
                )
                .expect("`CalcLength::new` admits no `auto` leaf"),
            Self::Sum(terms) => terms
                .iter()
                .map(|term| term.resolve(physical_basis, context))
                .sum(),
            Self::Scaled(term, factor) => term.resolve(physical_basis, context) * factor,
            Self::Min(terms) => terms
                .iter()
                .map(|term| term.resolve(physical_basis, context))
                .fold(f32::INFINITY, f32::min),
            Self::Max(terms) => terms
                .iter()
                .map(|term| term.resolve(physical_basis, context))
                .fold(f32::NEG_INFINITY, f32::max),
            Self::Clamp(terms) => {
                let [min, value, max] = &**terms;
                let value = value
                    .resolve(physical_basis, context)
                    .min(max.resolve(physical_basis, context));
                value.max(min.resolve(physical_basis, context))
            }
        }
    }

    /// Validates the expression and writes a structural key: equal expressions write equal keys.
    fn write_key(&self, key: &mut Vec<u32>) -> Result<(), CalcError> {
        let list = |tag: u32, terms: &[CalcExpression], key: &mut Vec<u32>| {
            if terms.is_empty() {
                return Err(CalcError::Empty);
            }
            key.extend([tag, terms.len() as u32]);
            terms.iter().try_for_each(|term| term.write_key(key))
        };
        match self {
            Self::Length(val) => {
                let (unit, value) = match *val {
                    Val::Auto => return Err(CalcError::Auto),
                    Val::Px(v) => (0, v.to_bits()),
                    Val::Percent(v) => (1, v.to_bits()),
                    Val::Vw(v) => (2, v.to_bits()),
                    Val::Vh(v) => (3, v.to_bits()),
                    Val::VMin(v) => (4, v.to_bits()),
                    Val::VMax(v) => (5, v.to_bits()),
                    Val::Em(v) => (6, v.to_bits()),
                    Val::Rem(v) => (7, v.to_bits()),
                    Val::Calc(CalcLength(id)) => (8, id),
                };
                key.extend([0, unit, value]);
                Ok(())
            }
            Self::Sum(terms) => list(1, terms, key),
            Self::Scaled(term, factor) => {
                key.extend([2, factor.to_bits()]);
                term.write_key(key)
            }
            Self::Min(terms) => list(3, terms, key),
            Self::Max(terms) => list(4, terms, key),
            Self::Clamp(terms) => list(5, &terms[..], key),
        }
    }
}

#[cfg(feature = "serialize")]
impl serde::Serialize for CalcLength {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.expression().serialize(serializer)
    }
}

#[cfg(feature = "serialize")]
impl<'de> serde::Deserialize<'de> for CalcLength {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let expression = CalcExpression::deserialize(deserializer)?;
        Self::new(expression).map_err(serde::de::Error::custom)
    }
}

/// One `calc()` length in a Taffy style, with the context its node was converted in.
struct Slot {
    expression: Arc<CalcExpression>,
    context: CalcContext,
}

/// The `calc()` lengths of the styles in a [`UiSurface`](crate::UiSurface).
///
/// Taffy stores a `calc()` length as an opaque word and asks the tree to resolve it during
/// layout. The word is a slot number here, so it needs no pointer into memory; the slots of a
/// node are released when its style is replaced or the node is removed.
#[derive(Default)]
pub(crate) struct CalcSlots {
    slots: Vec<Option<Slot>>,
    free: Vec<usize>,
    by_entity: EntityHashMap<Vec<usize>>,
}

impl CalcSlots {
    /// Releases the slots of `entity`'s previous style.
    pub(crate) fn release(&mut self, entity: Entity) {
        for slot in self.by_entity.remove(&entity).into_iter().flatten() {
            self.slots[slot] = None;
            self.free.push(slot);
        }
    }

    /// Collects the `calc()` lengths of `entity`'s new style.
    pub(crate) fn sink(&mut self, entity: Entity) -> CalcSink<'_> {
        CalcSink {
            slots: self,
            entity,
        }
    }

    fn insert(&mut self, entity: Entity, length: CalcLength, context: CalcContext) -> *const () {
        let slot = Slot {
            expression: length.expression(),
            context,
        };
        let index = match self.free.pop() {
            Some(index) => {
                self.slots[index] = Some(slot);
                index
            }
            None => {
                self.slots.push(Some(slot));
                self.slots.len() - 1
            }
        };
        self.by_entity.entry(entity).or_default().push(index);
        // Taffy keeps its own tag in the low three bits and reserves zero.
        core::ptr::without_provenance((index + 1) << 3)
    }

    /// Whether `entity`'s style holds any slot.
    #[cfg(test)]
    pub(crate) fn holds(&self, entity: Entity) -> bool {
        self.by_entity.contains_key(&entity)
    }

    /// Resolves the length Taffy stored as `word` against `physical_basis`.
    pub(crate) fn resolve(&self, word: *const (), physical_basis: f32) -> f32 {
        let index = (word.addr() >> 3) - 1;
        match &self.slots[index] {
            Some(slot) => slot.expression.resolve(physical_basis, &slot.context),
            None => unreachable!("Taffy resolved a released calc() slot"),
        }
    }
}

/// Where the conversion of one node's style stores its `calc()` lengths.
pub(crate) struct CalcSink<'a> {
    slots: &'a mut CalcSlots,
    entity: Entity,
}

impl CalcSink<'_> {
    /// Stores `length`, converted in `context`, and returns the word Taffy keeps for it.
    pub(crate) fn insert(&mut self, length: CalcLength, context: &LayoutContext) -> *const () {
        let context = CalcContext {
            scale_factor: context.scale_factor,
            physical_size: context.physical_size,
            em_size: context.em_size,
            rem_size: context.rem_size,
        };
        self.slots.insert(self.entity, length, context)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CONTEXT: CalcContext = CalcContext {
        scale_factor: 2.0,
        physical_size: Vec2::new(800.0, 600.0),
        em_size: 10.0,
        rem_size: 20.0,
    };

    fn length(val: Val) -> CalcExpression {
        CalcExpression::Length(val)
    }

    #[test]
    fn mixed_units_resolve_against_the_basis() {
        // calc(100% - 20px) of a 600 physical px basis at scale 2: 600 - 40.
        let width = CalcLength::new(CalcExpression::Sum(vec![
            length(Val::Percent(100.0)),
            CalcExpression::Scaled(Box::new(length(Val::Px(20.0))), -1.0),
        ]))
        .unwrap();
        assert_eq!(width.resolve(600.0, &CONTEXT), 560.0);

        // min(100%, 300px): the percentage wins below 600 physical px.
        let narrow = CalcLength::new(CalcExpression::Min(vec![
            length(Val::Percent(100.0)),
            length(Val::Px(300.0)),
        ]))
        .unwrap();
        assert_eq!(narrow.resolve(400.0, &CONTEXT), 400.0);
        assert_eq!(narrow.resolve(900.0, &CONTEXT), 600.0);

        // clamp(1rem, 10vw, 50%): 10vw is 80, between 40 and 150.
        let clamped = CalcLength::new(CalcExpression::Clamp(Box::new([
            length(Val::Rem(1.0)),
            length(Val::Vw(10.0)),
            length(Val::Percent(50.0)),
        ])))
        .unwrap();
        assert_eq!(clamped.resolve(300.0, &CONTEXT), 80.0);
        assert_eq!(clamped.resolve(100.0, &CONTEXT), 50.0);
    }

    #[test]
    fn equal_expressions_share_a_handle_and_invalid_ones_are_refused() {
        let make = || CalcExpression::Max(vec![length(Val::Em(2.0)), length(Val::Vh(5.0))]);
        assert_eq!(CalcLength::new(make()), CalcLength::new(make()));
        assert_eq!(
            CalcLength::new(CalcExpression::Sum(vec![length(Val::Auto)])),
            Err(CalcError::Auto)
        );
        assert_eq!(
            CalcLength::new(CalcExpression::Min(Vec::new())),
            Err(CalcError::Empty)
        );
    }
}

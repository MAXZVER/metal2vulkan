//! Lift statically addressed buffer pointers out of argument buffers into buffer parameters.
//!
//! # What this is for
//!
//! A device-buffer pointer stored in an `air.indirect_buffer` is otherwise lowered as a
//! physical-storage-buffer address: the module loads the 64-bit value from the argument buffer and
//! dereferences it. A consumer whose host has no buffer-device-address support, or whose guest
//! encodes an address the host cannot turn into a Vulkan device address (a guest GPU virtual
//! address), cannot run that module.
//!
//! When the shader names the field **statically** — a constant-index `getelementptr` of the
//! argument-buffer parameter, then a pointer `load` — the pointer is the same resource for the whole
//! invocation, so it can be a buffer parameter instead. This pass rewrites exactly that shape:
//!
//! ```text
//! %u = getelementptr inbounds %struct.UB, ptr addrspace(2) %ub, i64 0, i32 0
//! %0 = load ptr addrspace(2), ptr addrspace(2) %u, align 8
//! ```
//!
//! becomes a new entry parameter `%m2v.ab.N` and
//!
//! ```text
//! %0 = getelementptr inbounds i8, ptr addrspace(2) %m2v.ab.N, i64 0
//! ```
//!
//! with an `air.buffer` argument node at Metal location
//! [`crate::reflect::EMBEDDED_BUFFER_INDEX_BASE`]` + N`, copied from the field's own
//! `air.indirect_argument` node (address space, pointee layout, access), and an
//! `m2v.embedded_field` marker naming the owner and the field. Reflection reports the parameter as
//! a buffer whose `embedded_source` is that field; the consumer binds the resource the guest encoded
//! there. A field read any other way (a dynamic index, a pointer stored back) keeps the address
//! lowering.
//!
//! # Why the field ordinal is trusted only when the struct has no padding members
//!
//! The `getelementptr` names an LLVM struct member, and `air.struct_type_info` names AIR members by
//! byte offset. The two orders agree when the LLVM struct has exactly one member per AIR member; a
//! struct with explicit padding members does not, and its fields are left alone rather than
//! guessed.

use super::types::{tokenize, Tok};
use std::borrow::Cow;
use std::collections::HashMap;

/// The marker string the lifted parameter's argument node carries.
pub(crate) const MARKER: &str = "m2v.embedded_field";

/// One lifted field, as its marker states it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiftedField {
    /// Metal location of the new buffer parameter.
    pub location: u32,
    /// Kernel parameter index of the owning `air.indirect_buffer`.
    pub owner_param: u32,
    /// Metal location of the owning argument buffer.
    pub owner_location: u32,
    pub field_offset: u32,
    pub field_ordinal: u32,
    /// The field's `[[id(n)]]`.
    pub argument_index: u32,
}

/// Every lifted field marked in `ll`.
pub fn lifted_fields(ll: &str) -> Vec<LiftedField> {
    let mut out = vec![];
    for line in ll.lines() {
        if !line.contains(MARKER) {
            continue;
        }
        let Some(body) = node_body(line) else {
            continue;
        };
        let Some(at) = body.find(MARKER) else {
            continue;
        };
        let toks = tokenize(body);
        let location = location_of(&toks);
        let after: Vec<u32> = tokenize(&body[at..])
            .into_iter()
            .filter_map(|t| match t {
                Tok::Int(v) => Some(v),
                _ => None,
            })
            .collect();
        if let (
            Some(location),
            [owner_param, owner_location, field_offset, field_ordinal, argument_index, ..],
        ) = (location, after.as_slice())
        {
            out.push(LiftedField {
                location,
                owner_param: *owner_param,
                owner_location: *owner_location,
                field_offset: *field_offset,
                field_ordinal: *field_ordinal,
                argument_index: *argument_index,
            });
        }
    }
    out
}

fn node_body(line: &str) -> Option<&str> {
    let start = line.find("!{")? + 2;
    let end = line.rfind('}')?;
    (start <= end).then(|| &line[start..end])
}

fn location_of(toks: &[Tok]) -> Option<u32> {
    toks.windows(2).find_map(|w| match w {
        [Tok::Str(s), Tok::Int(v)] if s == "air.location_index" => Some(*v),
        _ => None,
    })
}

/// A member of an argument-buffer struct that holds a device-buffer pointer.
struct BufferField {
    ordinal: u32,
    offset: u32,
    /// Body of the field's own `air.buffer` node.
    node: String,
    argument_index: u32,
}

struct Owner {
    param: u32,
    location: u32,
    /// LLVM value name of the parameter, without `%`.
    value: String,
    fields: Vec<BufferField>,
}

/// Lift every statically addressed buffer field of every argument buffer of the entry point.
/// Borrows the input when there is nothing to lift.
pub fn lift(ll: &str) -> Cow<'_, str> {
    if !ll.contains("air.indirect_buffer") {
        return Cow::Borrowed(ll);
    }
    match lift_inner(ll) {
        Some(out) => Cow::Owned(out),
        None => Cow::Borrowed(ll),
    }
}

fn lift_inner(ll: &str) -> Option<String> {
    let nodes = super::collect_nodes(ll);
    // The entry: `!air.vertex|fragment|kernel = !{!S}`, `!S = !{ptr @f, ...}`.
    let (entry, stage_node) = ll.lines().find_map(|l| {
        let l = l.trim();
        [
            "!air.vertex = !{!",
            "!air.fragment = !{!",
            "!air.kernel = !{!",
        ]
        .iter()
        .find_map(|p| l.strip_prefix(p))
        .and_then(|rest| {
            rest.trim_end_matches('}')
                .split(',')
                .next()?
                .trim()
                .parse::<u32>()
                .ok()
        })
        .and_then(|s| {
            let body = nodes.get(&s)?;
            let f = body
                .split(',')
                .next()?
                .trim()
                .strip_prefix("ptr @")?
                .to_string();
            Some((f, s))
        })
    })?;
    // The argument list is the child of the stage node whose entries are argument nodes.
    let stage_body = nodes.get(&stage_node)?;
    let arg_list = tokenize(stage_body).into_iter().find_map(|t| match t {
        Tok::Ref(r) => nodes.get(&r).and_then(|b| {
            let refs: Vec<u32> = tokenize(b)
                .into_iter()
                .filter_map(|t| if let Tok::Ref(x) = t { Some(x) } else { None })
                .collect();
            refs.iter()
                .any(|x| {
                    nodes
                        .get(x)
                        .is_some_and(|n| n.contains("air.indirect_buffer"))
                })
                .then_some((r, refs))
        }),
        _ => None,
    })?;
    let (arg_list_id, arg_refs) = arg_list;

    // The entry's parameter names, in order.
    let define_line = ll
        .lines()
        .position(|l| l.starts_with("define ") && l.contains(&format!("@{entry}(")))?;
    let lines: Vec<&str> = ll.lines().collect();
    let (params_open, params_close) = param_list_span(lines[define_line], &entry)?;
    let params_text = &lines[define_line][params_open + 1..params_close];
    let param_names = split_top_level(params_text)
        .iter()
        .map(|p| p.rsplit_once('%').map(|(_, n)| n.trim().to_string()))
        .collect::<Option<Vec<_>>>()?;

    // Struct type definitions: `%struct.X = type { a, b, ... }` member counts.
    let mut struct_members: HashMap<&str, usize> = HashMap::new();
    for l in &lines {
        if let Some((name, rest)) = l.split_once(" = type {") {
            if name.starts_with('%') {
                let inner = rest.trim_end().trim_end_matches('}');
                struct_members.insert(name, split_top_level(inner).len());
            }
        }
    }

    let mut owners = vec![];
    for &arg in &arg_refs {
        let body = nodes.get(&arg)?;
        if !body.contains("\"air.indirect_buffer\"") {
            continue;
        }
        let toks = tokenize(body);
        let (Some(Tok::Int(param)), Some(location)) = (toks.first(), location_of(&toks)) else {
            continue;
        };
        let Some(info) = toks.windows(2).find_map(|w| match w {
            [Tok::Str(s), Tok::Ref(r)] if s == "air.struct_type_info" => Some(*r),
            _ => None,
        }) else {
            continue;
        };
        let fields = super::embedded::embedded_argument_members(&nodes, info)
            .into_iter()
            .filter_map(|(ordinal, offset, node)| {
                let n = nodes.get(&node)?;
                let nt = tokenize(n);
                if !matches!(nt.get(1), Some(Tok::Str(s)) if s == "air.buffer") {
                    return None;
                }
                Some(BufferField {
                    ordinal,
                    offset,
                    node: n.clone(),
                    argument_index: location_of(&nt)?,
                })
            })
            .collect::<Vec<_>>();
        let member_count = tokenize(nodes.get(&info)?)
            .windows(4)
            .filter(|w| matches!(w, [Tok::Int(_), Tok::Int(_), Tok::Int(_), Tok::Str(_)]))
            .count();
        if fields.is_empty() {
            continue;
        }
        let value = param_names.get(*param as usize)?.clone();
        owners.push((
            Owner {
                param: *param,
                location,
                value,
                fields,
            },
            member_count,
        ));
    }
    if owners.is_empty() {
        return None;
    }

    // Rewrite the body. GEP results that name a lifted field, then the loads through them.
    let mut gep_field: HashMap<String, (usize, usize)> = HashMap::new(); // value -> (owner, field)
    let mut lifted: Vec<(usize, usize)> = vec![]; // new parameter order
    let mut out_lines: Vec<String> = Vec::with_capacity(lines.len() + 8);
    let mut in_entry = false;
    for (i, line) in lines.iter().enumerate() {
        if i == define_line {
            in_entry = true;
            out_lines.push(String::new()); // patched below
            continue;
        }
        if in_entry && line.starts_with('}') {
            in_entry = false;
        }
        if !in_entry {
            out_lines.push((*line).to_string());
            continue;
        }
        let t = line.trim_start();
        let indent = &line[..line.len() - t.len()];
        if let Some((name, field)) = parse_field_gep(t, &owners, &struct_members) {
            gep_field.insert(name, field);
            out_lines.push((*line).to_string());
            continue;
        }
        if let Some((result, addrspace, src)) = parse_pointer_load(t) {
            let field = gep_field.get(src).copied().or_else(|| {
                // A load straight from the parameter is field 0.
                owners.iter().enumerate().find_map(|(o, (owner, _))| {
                    (owner.value == src)
                        .then(|| {
                            owner
                                .fields
                                .iter()
                                .position(|f| f.offset == 0)
                                .map(|f| (o, f))
                        })
                        .flatten()
                })
            });
            if let Some(field) = field {
                let slot = match lifted.iter().position(|x| *x == field) {
                    Some(s) => s,
                    None => {
                        lifted.push(field);
                        lifted.len() - 1
                    }
                };
                out_lines.push(format!(
                    "{indent}{result} = getelementptr inbounds i8, ptr addrspace({addrspace}) %m2v.ab.{slot}, i64 0"
                ));
                continue;
            }
        }
        out_lines.push((*line).to_string());
    }
    if lifted.is_empty() {
        return None;
    }
    if lifted.len() as u32 > crate::reflect::EMBEDDED_BUFFER_INDEX_COUNT {
        return None;
    }

    // The new parameters, appended to the entry's signature.
    let define = lines[define_line];
    let mut extra = String::new();
    for (slot, &(o, f)) in lifted.iter().enumerate() {
        let space = address_space(&owners[o].0.fields[f].node).unwrap_or(1);
        extra.push_str(&format!(
            ", ptr addrspace({space}) noundef \"air-buffer-no-alias\" %m2v.ab.{slot}"
        ));
    }
    out_lines[define_line] = format!(
        "{}{}{}",
        &define[..params_close],
        extra,
        &define[params_close..]
    );

    // The argument nodes, and the argument list that names them.
    let mut next_id = nodes.keys().copied().max().unwrap_or(0) + 1;
    let mut new_nodes = String::new();
    let mut new_refs = vec![];
    for (slot, &(o, f)) in lifted.iter().enumerate() {
        let owner = &owners[o].0;
        let field = &owner.fields[f];
        let param = param_names.len() + slot;
        let location = crate::reflect::EMBEDDED_BUFFER_INDEX_BASE + slot as u32;
        let body = retarget_node(&field.node, param as u32, location)?;
        new_nodes.push_str(&format!(
            "!{next_id} = !{{{body}, !\"{MARKER}\", i32 {}, i32 {}, i32 {}, i32 {}, i32 {}}}\n",
            owner.param, owner.location, field.offset, field.ordinal, field.argument_index
        ));
        new_refs.push(next_id);
        next_id += 1;
    }
    let list_prefix = format!("!{arg_list_id} = !{{");
    let mut patched_list = false;
    for l in out_lines.iter_mut() {
        if l.trim_start().starts_with(&list_prefix) && l.trim_end().ends_with('}') {
            let trimmed = l.trim_end().trim_end_matches('}').to_string();
            let sep = if trimmed.ends_with('{') { "" } else { ", " };
            let refs = new_refs
                .iter()
                .map(|r| format!("!{r}"))
                .collect::<Vec<_>>()
                .join(", ");
            *l = format!("{trimmed}{sep}{refs}}}");
            patched_list = true;
            break;
        }
    }
    if !patched_list {
        return None;
    }
    let mut out = out_lines.join("\n");
    out.push('\n');
    out.push_str(&new_nodes);
    Some(out)
}

/// `(open, close)` byte offsets of the entry's parameter list parentheses.
fn param_list_span(line: &str, entry: &str) -> Option<(usize, usize)> {
    let open = line.find(&format!("@{entry}("))? + entry.len() + 1;
    let mut depth = 0i32;
    let mut in_str = false;
    for (i, c) in line[open..].char_indices() {
        match c {
            '"' => in_str = !in_str,
            '(' if !in_str => depth += 1,
            ')' if !in_str => {
                depth -= 1;
                if depth == 0 {
                    return Some((open, open + i));
                }
            }
            _ => {}
        }
    }
    None
}

/// Split on commas outside parentheses, braces, brackets and quotes.
fn split_top_level(s: &str) -> Vec<&str> {
    let mut out = vec![];
    let (mut depth, mut in_str, mut start) = (0i32, false, 0usize);
    for (i, c) in s.char_indices() {
        match c {
            '"' => in_str = !in_str,
            '(' | '{' | '[' | '<' if !in_str => depth += 1,
            ')' | '}' | ']' | '>' if !in_str => depth -= 1,
            ',' if !in_str && depth == 0 => {
                out.push(s[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    if !s[start..].trim().is_empty() {
        out.push(s[start..].trim());
    }
    out
}

/// `%name = getelementptr inbounds [flags] %struct.T, ptr addrspace(2) %owner, i64 0, i32 F`
/// naming a lifted field of an owner whose LLVM struct has one member per AIR member.
fn parse_field_gep(
    t: &str,
    owners: &[(Owner, usize)],
    struct_members: &HashMap<&str, usize>,
) -> Option<(String, (usize, usize))> {
    let (name, rest) = t.split_once(" = getelementptr ")?;
    let parts = split_top_level(rest);
    // [type-with-flags, "ptr addrspace(2) %owner", "i64 0", "i32 F"]
    if parts.len() != 4 {
        return None;
    }
    let ty = parts[0].split_whitespace().last()?;
    let owner_value = parts[1].strip_prefix("ptr addrspace(2) %")?;
    if parts[2] != "i64 0" {
        return None;
    }
    let ordinal = parts[3].strip_prefix("i32 ")?.parse::<u32>().ok()?;
    let (o, (owner, member_count)) = owners
        .iter()
        .enumerate()
        .find(|(_, (owner, _))| owner.value == owner_value)?;
    if struct_members.get(ty).copied() != Some(*member_count) {
        return None;
    }
    let f = owner.fields.iter().position(|f| f.ordinal == ordinal)?;
    Some((name.trim().trim_start_matches('%').to_string(), (o, f)))
}

/// `%r = load ptr addrspace(N), ptr addrspace(2) %src, ...` -> (`%r`, N, `src`).
fn parse_pointer_load(t: &str) -> Option<(&str, u32, &str)> {
    let (result, rest) = t.split_once(" = load ptr addrspace(")?;
    let (space, rest) = rest.split_once("), ptr addrspace(2) %")?;
    let src = rest.split([',', ' ']).next()?;
    Some((result.trim(), space.parse().ok()?, src))
}

fn address_space(node: &str) -> Option<u32> {
    tokenize(node).windows(2).find_map(|w| match w {
        [Tok::Str(s), Tok::Int(v)] if s == "air.address_space" => Some(*v),
        _ => None,
    })
}

/// The field's `air.buffer` node with its leading index made the new parameter's and its
/// `air.location_index` made the lifted location.
fn retarget_node(body: &str, param: u32, location: u32) -> Option<String> {
    let mut parts: Vec<String> = body.split(',').map(|s| s.trim().to_string()).collect();
    if !parts.first()?.starts_with("i32 ") {
        return None;
    }
    parts[0] = format!("i32 {param}");
    let at = parts.iter().position(|p| p == "!\"air.location_index\"")?;
    *parts.get_mut(at + 1)? = format!("i32 {location}");
    Some(parts.join(", "))
}

#[cfg(test)]
mod tests {
    use super::*;

    const FRAGMENT: &str = r#"%struct.UB = type { ptr addrspace(2) }
%struct.U = type { <4 x float> }

define <4 x float> @fs(ptr addrspace(2) noundef readonly align 8 captures(none) dereferenceable(8) "air-buffer-no-alias" %ub) local_unnamed_addr #0 {
entry:
  %u = getelementptr inbounds %struct.UB, ptr addrspace(2) %ub, i64 0, i32 0
  %0 = load ptr addrspace(2), ptr addrspace(2) %u, align 8, !tbaa !22
  %v = getelementptr inbounds %struct.U, ptr addrspace(2) %0, i64 0, i32 0
  %1 = load <4 x float>, ptr addrspace(2) %v, align 16
  ret <4 x float> %1
}

!air.fragment = !{!14}
!14 = !{ptr @fs, !15, !17}
!15 = !{!16}
!16 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!17 = !{!18}
!18 = !{i32 0, !"air.indirect_buffer", !"air.buffer_size", i32 8, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !19, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"UB", !"air.arg_name", !"ub"}
!19 = !{i32 0, i32 8, i32 0, !"U", !"u", !"air.indirect_argument", !20}
!20 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !21, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"U", !"air.arg_name", !"u"}
!21 = !{i32 0, i32 16, i32 0, !"float4", !"v"}
!22 = !{!"any pointer"}
"#;

    /// ANGLE's uniform-block shape: the pointer load becomes a buffer parameter at the lifted
    /// location, with the field's own layout and a marker naming the owner and the field.
    #[test]
    fn a_static_pointer_field_becomes_a_buffer_parameter() {
        let out = lift(FRAGMENT);
        let out = out.as_ref();
        assert!(
            out.contains("%0 = getelementptr inbounds i8, ptr addrspace(2) %m2v.ab.0, i64 0"),
            "{out}"
        );
        assert!(out.contains(
            "\"air-buffer-no-alias\" %ub, ptr addrspace(2) noundef \"air-buffer-no-alias\" %m2v.ab.0) local_unnamed_addr"
        ), "{out}");
        assert!(out.contains("!17 = !{!18, !23}"), "{out}");
        let base = crate::reflect::EMBEDDED_BUFFER_INDEX_BASE;
        assert!(out.contains(&format!(
            "!23 = !{{i32 1, !\"air.buffer\", !\"air.location_index\", i32 {base}, i32 1, !\"air.read\""
        )), "{out}");
        assert_eq!(
            lifted_fields(out),
            vec![LiftedField {
                location: base,
                owner_param: 0,
                owner_location: 0,
                field_offset: 0,
                field_ordinal: 0,
                argument_index: 0,
            }]
        );
        // The pointee access is untouched.
        assert!(out
            .contains("%v = getelementptr inbounds %struct.U, ptr addrspace(2) %0, i64 0, i32 0"));
    }

    /// A module with no argument buffer is returned as it was, without a copy.
    #[test]
    fn nothing_to_lift_borrows() {
        let plain = "define void @k() {\nentry:\n  ret void\n}\n!air.kernel = !{!1}\n!1 = !{ptr @k, !2, !2}\n!2 = !{}\n";
        assert!(matches!(lift(plain), Cow::Borrowed(_)));
    }

    /// A field reached through a dynamic index is not a static field and keeps its address
    /// lowering.
    #[test]
    fn a_dynamic_index_is_not_lifted() {
        let dynamic = FRAGMENT.replace(
            "%u = getelementptr inbounds %struct.UB, ptr addrspace(2) %ub, i64 0, i32 0",
            "%u = getelementptr inbounds %struct.UB, ptr addrspace(2) %ub, i64 %i, i32 0",
        );
        assert!(matches!(lift(&dynamic), Cow::Borrowed(_)));
    }

    /// An LLVM struct with a padding member does not name AIR members by ordinal, so nothing is
    /// lifted from it.
    #[test]
    fn a_padded_struct_is_not_matched_by_ordinal() {
        let padded = FRAGMENT.replace(
            "%struct.UB = type { ptr addrspace(2) }",
            "%struct.UB = type { ptr addrspace(2), [8 x i8] }",
        );
        assert!(matches!(lift(&padded), Cow::Borrowed(_)));
    }
}

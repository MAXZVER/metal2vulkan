//! A statically addressed buffer pointer in an argument buffer binds as a descriptor when the
//! consumer asks for it.
//!
//! The shape is ANGLE's uniform block: a fragment reads a `constant U *` member of an argument
//! buffer at `[[buffer(0)]]`. With `embedded_buffers_as_descriptors` the module must translate
//! with no device-address lowering left, and reflection must report one buffer at the lifted
//! location whose `embedded_source` names the owner field - and no descriptor-less embedded entry
//! for the same field, which a consumer would otherwise refuse.

use metal2vulkan::passes::{Stage, TransformOptions};
use metal2vulkan::reflect::{ResourceKind, EMBEDDED_BUFFER_INDEX_BASE};
use metal2vulkan::translate_sanitized_native_reflected;

const UNIFORM_BLOCK_FRAGMENT: &str = r#"target triple = "spirv-unknown-vulkan1.2"

%struct.UB = type { ptr addrspace(2), <4 x float> }
%struct.U = type { <4 x float> }

define <4 x float> @fs(ptr addrspace(2) noundef readonly align 16 "air-buffer-no-alias" %ub) {
entry:
  %u = getelementptr inbounds %struct.UB, ptr addrspace(2) %ub, i64 0, i32 0
  %0 = load ptr addrspace(2), ptr addrspace(2) %u, align 8
  %v = getelementptr inbounds %struct.U, ptr addrspace(2) %0, i64 0, i32 0
  %1 = load <4 x float>, ptr addrspace(2) %v, align 16
  %c = getelementptr inbounds %struct.UB, ptr addrspace(2) %ub, i64 0, i32 1
  %2 = load <4 x float>, ptr addrspace(2) %c, align 16
  %3 = fadd <4 x float> %1, %2
  ret <4 x float> %3
}

!air.fragment = !{!0}
!0 = !{ptr @fs, !1, !3}
!1 = !{!2}
!2 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!3 = !{!4}
!4 = !{i32 0, !"air.indirect_buffer", !"air.buffer_size", i32 32, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !5, !"air.arg_type_size", i32 32, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"UB", !"air.arg_name", !"ub"}
!5 = !{i32 0, i32 8, i32 0, !"U", !"u", !"air.indirect_argument", !6, i32 16, i32 16, i32 0, !"float4", !"c", !"air.indirect_argument", !8}
!6 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !7, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"U", !"air.arg_name", !"u"}
!7 = !{i32 0, i32 16, i32 0, !"float4", !"v"}
!8 = !{i32 1, !"air.indirect_constant", !"air.location_index", i32 1, i32 1, !"air.arg_type_name", !"float4", !"air.arg_name", !"c"}
"#;

/// `PhysicalStorageBufferAddresses`, the capability a device-address dereference needs.
const PHYSICAL_STORAGE_BUFFER_ADDRESSES: u32 = 5347;

fn declares_capability(spirv: &[u8], capability: u32) -> bool {
    let words: Vec<u32> = spirv
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
        .collect();
    let mut at = 5;
    while at < words.len() {
        let count = (words[at] >> 16) as usize;
        if words[at] & 0xffff == 17 && words.get(at + 1) == Some(&capability) {
            return true;
        }
        if count == 0 {
            break;
        }
        at += count;
    }
    false
}

fn scratch(label: &str) -> std::path::PathBuf {
    let directory = std::env::temp_dir().join(format!(
        "m2v_embedded_descriptors_{}_{}",
        std::process::id(),
        label
    ));
    std::fs::create_dir_all(&directory).expect("scratch directory");
    directory
}

#[test]
fn a_uniform_block_pointer_binds_as_a_lifted_buffer() {
    let options = TransformOptions {
        embedded_buffers_as_descriptors: true,
        ..TransformOptions::default()
    };
    let (spirv, reflection) = translate_sanitized_native_reflected(
        UNIFORM_BLOCK_FRAGMENT,
        Stage::Fragment,
        &scratch("lifted"),
        options,
    )
    .unwrap_or_else(|error| panic!("the uniform-block fragment translates: {error}"));
    assert!(!spirv.is_empty());
    assert!(
        !declares_capability(&spirv, PHYSICAL_STORAGE_BUFFER_ADDRESSES),
        "the module dereferences no device address"
    );
    let lifted: Vec<_> = reflection
        .bindings
        .iter()
        .filter(|b| b.kind == ResourceKind::Buffer && b.embedded_source.is_some())
        .collect();
    assert_eq!(lifted.len(), 1, "{:#?}", reflection.bindings);
    let lifted = lifted[0];
    assert_eq!(lifted.metal_index, EMBEDDED_BUFFER_INDEX_BASE);
    let source = lifted.embedded_source.expect("source");
    assert_eq!(source.buffer_index, 0);
    assert_eq!(source.field_offset, 0);
    assert_eq!(source.argument_index, 0);
    let descriptor = lifted
        .descriptor
        .expect("a lifted buffer consumes a descriptor");
    assert_eq!(
        Some(descriptor.binding),
        reflection
            .descriptor_layout
            .buffer_binding(EMBEDDED_BUFFER_INDEX_BASE)
    );
    assert!(
        !reflection
            .bindings
            .iter()
            .any(|b| b.kind == ResourceKind::EmbeddedArgBufferBuffer),
        "the field is reached through the lifted buffer: {:#?}",
        reflection.bindings
    );
    assert!(
        !reflection
            .bindings
            .iter()
            .any(|b| b.kind == ResourceKind::BufferAddressTable),
        "no device address is left to look up: {:#?}",
        reflection.bindings
    );
    // The owner stays a buffer the consumer binds: the inline constant is read from it.
    assert!(reflection
        .bindings
        .iter()
        .any(|b| b.kind == ResourceKind::Buffer && b.metal_index == 0));
}

#[test]
fn without_the_option_the_field_keeps_its_address_lowering() {
    let (_spirv, reflection) = translate_sanitized_native_reflected(
        UNIFORM_BLOCK_FRAGMENT,
        Stage::Fragment,
        &scratch("address"),
        TransformOptions::default(),
    )
    .unwrap_or_else(|error| panic!("the uniform-block fragment translates: {error}"));
    assert!(reflection
        .bindings
        .iter()
        .any(|b| b.kind == ResourceKind::EmbeddedArgBufferBuffer));
    assert!(!reflection
        .bindings
        .iter()
        .any(|b| b.metal_index >= EMBEDDED_BUFFER_INDEX_BASE && b.kind == ResourceKind::Buffer));
}

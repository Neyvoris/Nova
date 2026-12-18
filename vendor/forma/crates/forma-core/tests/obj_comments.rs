use forma_core::import::read_obj_bytes;

#[test]
fn imports_face_records_with_inline_comments() {
    let obj = b"# triangle\nv 0 0 0\nv 1 0 0 # right\nv 0 1 0\nf -3 -2 -1 # face\n";
    let mesh = read_obj_bytes(obj).unwrap();
    assert_eq!(mesh.verts.len(), 3);
    assert_eq!(mesh.faces.len(), 1);
}

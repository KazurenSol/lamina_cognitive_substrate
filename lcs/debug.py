def print_anchor_stats(memory):
    print("\n[ANCHORS]")
    for aid, data in memory.anchors.items():
        print(f"{aid} count={data['count']} stability={data['stability']:.2f}")

def print_composites(comp_mem):
    print("\n[COMPOSITES]")
    for key, data in comp_mem.composites.items():
        print(
            f"{data['id']} members={data['members']} "
            f"pos_ctx={data.get('pos_ctx')} "
            f"relations={data.get('relations')} "
            f"count={data['count']} stability={data['stability']:.2f}"
        )
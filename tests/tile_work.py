"""A WORK FUNCTION (docs/specs/floor/floor.md#the-work-function): the graph's `sample::tile()` as a function of its cell, `{"n": windows}`,
the same work `tests/floor/tile.work.json` declares with expressions, here computed from the descriptor and the cell and composed with
warpline's helpers (docs/specs/floor/floor.md#composing-the-work): `//:tile_floor_function_bound` and the floor's tests call it by its
name, `tile_work:work`."""
from warpline.compose import overlap, piece, serial, then, work as compose


def work(descriptor: dict, cell: dict) -> dict:
    """The work, from the kernel's descriptor (this sample reads none of it) and its cell: the work alone, no rate."""
    n = int(cell["n"])
    return compose(
        then(serial(piece("producer", "tick", issue={"control": n}),
                    why="the window's anchor: ten cycles a window, before the load is issued"),
             overlap(piece("producer", "load", hbm={"read": n * 8000}, issue={"global": n * 16}),
                     piece("consumer", "tick", issue={"control": n})),
             overlap(piece("producer", "compute", issue={"float": n * 200}),
                     piece("consumer", "serve", hbm={"read": n * 2000}, issue={"float": n * 400})),
             overlap(piece("producer", "drain"), piece("consumer", "idle", hbm={"read": n * 1000}))),
        kernel="^sample::tile\\(")

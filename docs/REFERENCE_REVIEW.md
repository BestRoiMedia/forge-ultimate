# Reference review: grading a finished model against its drawings

Two read-only commands grade a finished GLB against the drawings it was built from. They are
meant to be run by a different agent from the one that built the model. Neither changes the model.

Both draw the model on the CPU in each drawing's own pixel grid, so results are the same on any
machine and need no GPU.

```sh
build/forge-ultimate reference-agreement model.glb --views views.json --out review/agreement
build/forge-ultimate reference-agreement new.glb --views views.json --out review/compare --against old.glb
build/forge-ultimate reference-coverage  model.glb --views views.json --out review/coverage
```

## The views file

```json
{
  "image": "reference.png",
  "views": [
    {"name": "front",   "yaw_deg": 0,   "origin_px": [249, 864],  "pixels_per_meter": 471.35, "crop_px": [0, 0, 505, 887]},
    {"name": "profile", "yaw_deg": 90,  "origin_px": [665, 865],  "pixels_per_meter": 471.35, "crop_px": [505, 0, 831, 887]}
  ],
  "regions": [
    {"name": "waist and skirt", "view": "front", "rect_px": [0, 400, 505, 625]}
  ]
}
```

- `image` is the sheet; a view may name its own `image` instead. Paths are relative to the views file.
- `crop_px` is `[x0, y0, x1, y1]` on that image. `origin_px` is where world (0,0,0) appears, in
  the same uncropped pixels. `pixels_per_meter` is the drawing's scale.
- `yaw_deg` turns the camera around the character: 0 looks at the front (+Z), 90 at the character's
  left (+X), 180 at the back. `pitch_deg` raises it. `toward_camera` and `up` vectors may be given
  instead; screen-right is `up × toward_camera`, the same rule as surface-contract `reference_views`.
- `regions` are optional named rectangles to grade separately. A region without `view` applies to
  every view. Regions with the same name are added together across views.
- A view used only by `reference-coverage` needs no image, just `size_px` or `crop_px`.

## reference-agreement: is the drawn detail really there?

A silhouette score only grades the outline. A torn, layered skirt can become a smooth sack with
the tears painted on and still score 96%. This check looks inside the outline.

For every view it finds the edges the artist drew (folds, tears, straps, seams), ignoring the
outline itself, and looks each one up in the model within `--tolerance-px` (default 6) and within
30 degrees of the same direction:

| Verdict | Meaning | Colour in the picture |
|---|---|---|
| `sculpted` | Real shape is there: grey clay changes brightness under one of four lights, or one layer steps in front of another | green |
| `painted_only` | Only the model's colour has the edge | amber |
| `missing` | Neither | red |
| `model_shape_not_in_drawing` | Shape in the model that no drawn edge explains | blue |

Edges are judged by contrast relative to local brightness, so a fold in dark cloth counts the same
as one in pale cloth.

**`sculpted_score` is the number to watch.** A busy model has edges everywhere, so some drawn edges
would land on a model edge by luck. The check measures that luck by looking each edge up again at
four shifted positions (`chance_sculpted`) and removes it: 0 means no better than luck, 1 means
every drawn edge is sculpted.

The report (`agreement.json`, and a shorter summary on stdout) gives these numbers overall, per
view, per named region, per eighth of the figure's height, and per model part. Each view also gets
`NAME-agreement.png`: drawing, model colour, model as grey clay, verdict.

Three more numbers per view:

- `silhouette_iou`: outline agreement, for comparison with older reports.
- `surface_relief_mm`: how far the surface stands in and out compared with its own surroundings over
  a finger's width. Edges in the right places can still be a flat engraving; this is a rough check
  on whether the form has depth. Depth steps between limbs count too, so compare like with like.
- `colour_darker_than_real_materials`: share of the model's unlit colour below sRGB 30. Real
  materials are rarely that dark, so a high value means shadows are painted into the colour.
- `shading_edges` splits out drawn edges where brightness changes but hue does not. These are more
  likely folds than patterns, so `shading_edges.painted_only` is the share of likely folds that are
  only paint.

`--against old.glb` grades both models and prints the change in `sculpted_score`, `missing` and
`painted_only` overall and for every region.

### Limits

- It compares where edges are. It does not judge likeness, colour, proportions, or depth along the
  sightline. A fold that pushes out where it should push in still counts as sculpted.
- Stains and printed patterns are rightly paint. `painted_only` is a fault only for folds, tears and
  layer edges; the picture shows which.
- Scores move with `--edge-threshold` and `--tolerance-px`. Compare models at the same settings.
  On the test character the order of the regions stayed the same from 0.05 to 0.10.
- The drawing's page colour is taken from its border; drawings on busy backgrounds need an alpha
  channel.
- Skinned models are graded in their stored rest pose. `KHR_texture_transform` is not applied.

## reference-coverage: what did nobody draw?

Four drawings never show the whole character. Whatever they miss, the builder guessed.

The check first finds the model's outside surface: everything that can be seen squarely (within
about 70 degrees) from at least one of 62 directions around it. Insides of layers and anything
buried are left out. It then reports how much of that outside surface the drawings show:

- `shown_squarely`: faced by at least one drawing.
- `shown_only_edge_on`: seen, but only at a glancing angle.
- `never_shown`: in no drawing at all.
- `guessed`: the last two together.

`parts` lists the same for every part of the model, largest gap first.

`requests` is the short list of extra flat-on drawings that would show the most guessed surface,
chosen greedily; level views win near-ties because they are what artists and image tools draw best.
Each request has a direction in words and in degrees, a frame in metres, the parts it mostly shows,
a ready-made sentence to ask for the drawing (`ask`), and a guide picture `request-N.png`: the
current model from that side in grey clay with the guessed surface in orange. The guide's scale and
origin are included so the new drawing can be added to the views file as it stands.

### Limits

- It says what was not drawn. It cannot say whether the guess is good.
- Front is taken as +Z and up as +Y when wording directions.
- Visibility is tested at four points per triangle, so very large triangles are graded coarsely.
- A drawing only counts if its camera is calibrated in the views file.

## Tests

`reference_review_contract` builds a wall panel with three raised bars and grades it against a
drawing of itself (sculpted), against the same drawing with the bars removed from the model
(missing, while the outline still agrees), with the bars painted onto the flat panel (painted
only), and with bars the drawing never had (shape not in the drawing). It checks that one drawing
of a cube shows one face in six, that the requested views cover the rest, that six drawings leave
nothing to guess, and that a box hidden inside the cube is not counted.

## game-weight: a lighter copy that keeps its layers

A model built at full detail is too heavy for a game. `game-weight` writes a lighter copy and
leaves the source untouched:

```sh
build/forge-ultimate game-weight model.glb model-60k.glb --triangles 60000 [--part mantle=9000] [--report report.json]
```

- Every part keeps its own node, name, material, textures and texture layout. Only the triangle
  count changes. Skin weights and joints, when present, are carried along.
- The budget is shared between parts by their surface area and how many triangles they started
  with, so a small part made of very many triangles gives up more than the body. No part goes
  below 300 triangles. `--part NAME=TRIANGLES` sets one part's number directly.
- Vertices that are identical in every respect are joined first. A part with no texture layout
  whose corners are all split (flat shading) is joined wherever points coincide and reported as
  `joined_at_coincident_points`. A textured part is never joined across its texture seams; if it
  cannot reach its number it stops early and the report says so (`reached_budget: false`).
- Parts with blend shapes, primitive extensions or no index list are copied as they are and listed
  with the reason. Compressed geometry is refused.

The command then draws source and copy from eight sides and reports the worst outline match, the
mean and 99th-percentile movement of the surface in millimetres, and the width of one pixel of
that comparison. Follow it with `reference-agreement NEW.glb --against SOURCE.glb` to see how much
drawn detail the lighter copy lost.

On the fresh reference armored character rebuild: 783,244 to 59,984 triangles and 84.5 to 11.4 MB in one second;
outline match 99.4%, mean surface movement 2.5 mm; `sculpted_score` 0.219 to 0.212.

Limits: textures are not resized or repacked; there are no automatic lower-detail steps (run it
again with smaller budgets); the movement figures come from eight level views, so the top and
underside are not measured.

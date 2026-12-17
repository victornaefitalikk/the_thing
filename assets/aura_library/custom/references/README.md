# Custom aura references

Put user-supplied reveal screenshots or frame images in this folder.

Add an entry for each aura in `assets/aura_library/aura_names.json`, for example:

```json
{
  "name": "Example Aura",
  "slug": "example-aura",
  "tier": "Legendary",
  "rarity": 100000,
  "aliases": [],
  "video_file": "Example Aura Opening.mp4",
  "reference_images": [
    "custom/references/example_aura_01.png",
    "custom/references/example_aura_02.png"
  ]
}
```

Use full reveal frames, not only Collection artwork, whenever possible. Multiple moments from the same opening help Jane compare the star, color, and background. Paths in `reference_images` are relative to `assets/aura_library/`.

Names and rarity values are metadata only. Jane still requires actual reference images and a strong multi-frame visual match before showing an exact aura name.

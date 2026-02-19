from PIL import Image

def apply_style(content_path, style_path, output_path):
    content = Image.open(content_path).convert("RGB")
    style = Image.open(style_path).convert("RGB")

    # Resize style to match content
    style = style.resize(content.size)

    # Blend images
    output = Image.blend(content, style, alpha=0.5)

    output.save(output_path)
    print(f"Saved: {output_path}")

# 🔥 List of combos
combos = [
    ("content1.jpg", "style1.jpg", "output1.jpg"),
    ("content1.jpg", "style2.jpg", "output2.jpg"),
    ("content2.jpg", "style1.jpg", "output3.jpg"),
    ("content2.jpg", "style2.jpg", "output4.jpg"),
]

# Run all combos
for content, style, output in combos:
    apply_style(content, style, output)

print("All style transfers completed!")

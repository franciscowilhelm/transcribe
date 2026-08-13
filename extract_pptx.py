#!/usr/bin/env python3
"""
Extract structural content from PowerPoint PPTX files.
Outputs slide titles, subtitles, and bullet points in a readable format.
"""

import sys
from pathlib import Path

try:
    from pptx import Presentation
    from pptx.util import Pt
except ImportError:
    print("Error: python-pptx not installed. Run: pip install python-pptx")
    sys.exit(1)


def extract_text_from_shape(shape):
    """Extract text from a shape, preserving paragraph structure."""
    if not shape.has_text_frame:
        return []
    
    paragraphs = []
    for para in shape.text_frame.paragraphs:
        text = para.text.strip()
        if text:
            level = para.level  # Indentation level (0 = top level)
            paragraphs.append((level, text))
    return paragraphs


def extract_pptx(filepath, output_format="text"):
    """
    Extract content from a PPTX file.
    
    Args:
        filepath: Path to the PPTX file
        output_format: "text" for readable output, "markdown" for MD format
    """
    prs = Presentation(filepath)
    output = []
    
    for slide_num, slide in enumerate(prs.slides, 1):
        slide_content = {
            "number": slide_num,
            "title": None,
            "subtitle": None,
            "content": []
        }
        
        # Extract title
        if slide.shapes.title:
            slide_content["title"] = slide.shapes.title.text.strip()
        
        # Process all shapes
        for shape in slide.shapes:
            # Skip the title shape (already processed)
            if shape == slide.shapes.title:
                continue
            
            # Check for subtitle placeholder
            if shape.is_placeholder:
                from pptx.enum.shapes import PP_PLACEHOLDER
                if hasattr(shape, 'placeholder_format'):
                    ph_type = shape.placeholder_format.type
                    if ph_type == PP_PLACEHOLDER.SUBTITLE:
                        if shape.has_text_frame:
                            slide_content["subtitle"] = shape.text_frame.text.strip()
                        continue
            
            # Extract text content from other shapes
            paragraphs = extract_text_from_shape(shape)
            slide_content["content"].extend(paragraphs)
        
        output.append(slide_content)
    
    return output


def format_as_text(slides):
    """Format extracted slides as readable plain text."""
    lines = []
    
    for slide in slides:
        lines.append(f"{'='*60}")
        lines.append(f"SLIDE {slide['number']}")
        lines.append(f"{'='*60}")
        
        if slide["title"]:
            lines.append(f"Title: {slide['title']}")
        
        if slide["subtitle"]:
            lines.append(f"Subtitle: {slide['subtitle']}")
        
        if slide["content"]:
            lines.append("")
            lines.append("Content:")
            for level, text in slide["content"]:
                indent = "  " * level
                bullet = "•" if level == 0 else "◦" if level == 1 else "-"
                lines.append(f"{indent}{bullet} {text}")
        
        lines.append("")
    
    return "\n".join(lines)


def format_as_markdown(slides):
    """Format extracted slides as Markdown."""
    lines = []
    
    for slide in slides:
        # Slide title as H2
        title = slide["title"] or f"Slide {slide['number']}"
        lines.append(f"## {slide['number']}. {title}")
        lines.append("")
        
        if slide["subtitle"]:
            lines.append(f"*{slide['subtitle']}*")
            lines.append("")
        
        if slide["content"]:
            for level, text in slide["content"]:
                indent = "  " * level
                lines.append(f"{indent}- {text}")
            lines.append("")
    
    return "\n".join(lines)


def main():
    if len(sys.argv) < 2:
        print("Usage: python extract_pptx.py <file.pptx> [--markdown]")
        print("       python extract_pptx.py <file.pptx> [--output <outfile>]")
        sys.exit(1)
    
    filepath = sys.argv[1]
    output_format = "text"
    output_file = None
    
    # Parse arguments
    if "--markdown" in sys.argv or "-m" in sys.argv:
        output_format = "markdown"
    
    if "--output" in sys.argv or "-o" in sys.argv:
        try:
            idx = sys.argv.index("--output") if "--output" in sys.argv else sys.argv.index("-o")
            output_file = sys.argv[idx + 1]
        except (IndexError, ValueError):
            print("Error: --output requires a filename")
            sys.exit(1)
    
    # Check file exists
    if not Path(filepath).exists():
        print(f"Error: File not found: {filepath}")
        sys.exit(1)
    
    # Extract and format
    try:
        slides = extract_pptx(filepath)
        
        if output_format == "markdown":
            result = format_as_markdown(slides)
        else:
            result = format_as_text(slides)
        
        # Output
        if output_file:
            with open(output_file, "w", encoding="utf-8") as f:
                f.write(result)
            print(f"Output written to: {output_file}")
        else:
            print(result)
        
        # Summary
        print(f"\n--- Extracted {len(slides)} slides ---")
        
    except Exception as e:
        print(f"Error processing file: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

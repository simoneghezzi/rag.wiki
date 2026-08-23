## [Document AI: From OCR to Agentic Doc Extraction](https://www.deeplearning.ai/courses/document-ai-from-ocr-to-agentic-doc-extraction)

Document parsing is about extracting structured, machine-readable data, such as markdown or HTML (for humans and LLMs) or JSON (for analytics), and meaning from unstructured documents designed for humans, such as pdf, word, powerpoint, images, etc.  
Traditionally, parsing was OCR + regex; today, it is typically done by an LLM Agent, that uses OCR and other tools to do the job. the LLM is the brain, OCR the eyes, and other tools can be the hands. The LLM uses a sort of ReAct (Reason-->Act) loop, there it understands the user intent, reasons about it, calls tools as needed, and finally observe the results, in a user-readable loop that allows both the agent to correct himself, but also the programmer to de-bug it and improve its performance.  
    
OCR does not understand characters, i.e. a header vs. a value, totals, tables, footnote,etc.  
The LLM Agent uses the OCR as a tool and then makes sense of it, i.e. find the total amount in an invoice.  

OCR takes images and produced text, with no understanding of it.  
Typically works in 2 phases:  
1. clean image  
2. pattern match to recognize characters  
  
Among many OCR products, 2 represent the different evolution phases:
- **Tesseract** is a mix rule-based + deep learning model, with a lot of programming behind, developed by HP in the 1980's as rule-based only,  open sourced in 2005, further developed by google to add the deep learning part.
- **PaddleOCR** is deep learning based, and essentially adds a couple of steps at the beginning, where it first detects text in the image, cleans the backfround, rotates the while image or parts of it to make it horizontal, and only then then tries to make sense of it. It scores better than Tesseract, but requires more CPU/GPU.
  
Today's options:  
<img width="600" height="300" alt="image" src="https://github.com/user-attachments/assets/1bdcf2a1-8631-4b77-ae88-f9c5773012bc" />
---  
  
How PaddleOCR processes an image:  
<img width="650" height="350" alt="image" src="https://github.com/user-attachments/assets/91d6e036-1f82-4d34-8e27-19cfa895d98f" />
---  
  
See how PaddleOCR first processes the image (i.e. background, rotation) before reading the text in it:  
<img width="400" height="450" alt="image" src="https://github.com/user-attachments/assets/a41a9af3-e174-4118-a8c6-7adbb39f6f79" />
---
<img width="400" height="450" alt="image" src="https://github.com/user-attachments/assets/8528fc1a-3bb3-4e3e-b555-984d6f98a73a" />



 


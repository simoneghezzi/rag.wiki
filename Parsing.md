## Executive summary:  
The goal is to produce clean text that will be read by one or more of the following: a database (called field-extraction or key-value-pair extraction), a RAG, an LLM, a person.  
Each of them is a separate use case; however, for now we can approximate as follows:  
  - database and RAG --> JSON structure  
  - LLM and human --> Markdown  

In order to cover all 4 use cases, for each page of the document, we want to produce:  
  - **a clean, human-readable markdown** file for humans and the LLM, with titles, text, tables formatted as markdown tables, charts descripted in text format; Ideally, it contains the chunk IDs, invisible HTML tags, for easy search if needed  
  
<img width="971" height="484" alt="Screenshot 2026-08-29 at 15 36 37" src="https://github.com/user-attachments/assets/09149ae3-5092-4eeb-8bb6-ff89f058b03c" />
  
- **A well-structured JSON dictionary** with a list of chunks for the RAG, where each chunk is an element of the layout of the page: a paragraph, a table, a chart, etc. Each text will be then embedded into a vector (i.e. of size 1000+). Each chunk contains metadata, including a reference to the page where the data came from, the coordinates of the chunk within the page image, so that retrieval can then show a photo of the chunk within the page; in this way, the user can validate the response to her question.  
  
<img width="633" height="183" alt="Screenshot 2026-08-29 at 12 26 04" src="https://github.com/user-attachments/assets/3f76960a-f26c-4d07-9500-08c85117ab78" />  
  
<img width="1208" height="291" alt="Screenshot 2026-08-29 at 15 40 41" src="https://github.com/user-attachments/assets/bb82edaf-e2dc-4d90-85e2-803b8914b3f2" />
  
  
## Document AI: From OCR to Agentic Doc Extraction   
[see course on Deeplearning.ai](https://www.deeplearning.ai/courses/document-ai-from-ocr-to-agentic-doc-extraction)  
  
Document parsing is about extracting structured, machine-readable data, such as markdown or HTML (for humans and LLMs) or JSON (for analytics), and meaning from unstructured documents designed for humans, such as pdf, word, powerpoint, images, etc.  
Traditionally, parsing was OCR + regex; today, it is typically done by an LLM Agent, that uses OCR and other tools to do the job. the LLM is the brain, OCR the eyes, and other tools can be the hands. The LLM uses a sort of ReAct (Reason-->Act) loop, there it understands the user intent, reasons about it, calls tools as needed, and finally observe the results, in a user-readable loop that allows both the agent to correct himself, but also the programmer to de-bug it and improve its performance.  
    
OCR does not understand characters, i.e. a header vs. a value, totals, tables, footnote,etc.  
The LLM Agent uses the OCR as a tool and then makes sense of it, i.e. find the total amount in an invoice.  

OCR takes 2-dimensional images and produces 1-dimensional text, with no understanding of it.  
Typically works in 2 phases:  
1. clean image  
2. pattern match to recognize **printed** characters (hand-writing is currently less accurate and requires separate training) 
  
Among many OCR products, 2 represent the different evolution phases:
- **Tesseract** is a mix rule-based + deep learning model, with a lot of programming behind, developed by HP in the 1980's as rule-based only,  open sourced in 2005, further developed by Google to add the deep learning part.
- **PaddleOCR** is deep learning based, and essentially adds a couple of steps at the beginning, where it first detects text in the image, cleans the background, rotates the while image or parts of it to make it horizontal, and only then then tries to make sense of it. It scores better than Tesseract, but requires more CPU/GPU.
  
Today's options:  
<img width="600" height="300" alt="image" src="https://github.com/user-attachments/assets/1bdcf2a1-8631-4b77-ae88-f9c5773012bc" />
  
How PaddleOCR processes an image:  
<img width="650" height="350" alt="image" src="https://github.com/user-attachments/assets/91d6e036-1f82-4d34-8e27-19cfa895d98f" />
  
See how PaddleOCR first processes the image (i.e. background, rotation) before reading the text in it:  
<img width="400" height="450" alt="image" src="https://github.com/user-attachments/assets/a41a9af3-e174-4118-a8c6-7adbb39f6f79" />

<img width="400" height="450" alt="image" src="https://github.com/user-attachments/assets/8528fc1a-3bb3-4e3e-b555-984d6f98a73a" />
  
OCR is the foundational step, upon which all further data engineering sits: an error in the OCR can make it impossible to all downstream processes and tools to interpret the document correctly. Let's see this in more detail and how this can be mitigated:  

- **Agent:** Adding the agentic LLM on top of PaddleOCR can help make sense of the context and correct some mistakes. In the example below, the OCR misinterpretes the number of FLOPS (i.e. 1020 instead of 10^20), but the LLM corrects, as this is the typical magnitude when talking about FLOPS:  
  
<img width="781" height="526" alt="image" src="https://github.com/user-attachments/assets/c1f912d1-eb3c-4477-802c-9415e2e53277" />  
  
<img width="810" height="465" alt="image" src="https://github.com/user-attachments/assets/f2f1087a-a59f-4616-a72e-303ee88ce5b7" />  
  
However, when the OCR

- **Layout detection (or LDA = document layout analysis):** a separate neural net that reads the image, not looking for text, but to objects such as title, footnote, caption, table, charts, etc. i.e. PaddleOCR has a library that detects layout of the pages:  
  
<img width="786" height="893" alt="image" src="https://github.com/user-attachments/assets/b70ec963-c60f-44e9-9052-9cda29753dc2" />  
  
<img width="781" height="900" alt="image" src="https://github.com/user-attachments/assets/e0ab826c-bd33-41e7-a447-28eff0c39d12" />  
  
However, this is not perfect, as you can see here below, it should split 2 tables, but considers them as one:  
  
<img width="627" height="772" alt="image" src="https://github.com/user-attachments/assets/dfb2fca4-438a-4758-9ddb-964d48edc498" />  
  
- **Reading order detection:** determines the correct sequence to read the layout components; Microsoft open sourced **LayoutReader**, trained on half a million bank documents, which predicts the reading order well.  
  
<img width="552" height="356" alt="image" src="https://github.com/user-attachments/assets/8cbd94ce-fd09-4046-a0ea-ae87d2732951" />  
  
Still, charts, diagrams and other visual representations like the one below cannot be interpreted, the message is not really understood:  
  
<img width="784" height="659" alt="Screenshot 2026-08-23 at 12 25 28" src="https://github.com/user-attachments/assets/4d842951-3730-4606-83d4-ccb54b64252a" />
  
- This has been tackled with specialized models, i.e. one for forms, one for tables, one for hand-writing, etc.  
- Today, VLMs **(Vision-Language Models)** seem to be able to unify all such tools in one; a VLM splits the image in small patches, converts each to a random vector, then applies self-attention to produce the final vector representation. These vectors are sent to a projector that magically converts them to some sort of vecor(s) that the LLM can interpret. The LLM then produces a textual desription of the image. Essentially, it's like an LLM, but with a visual step in front of it. VLMs can do a good job but today have limitations; the ideal approach is to combine layout detection with VLMs, so that i.e. each layout component is given to the VLM separately, so the VLM does not get confused  
  
<img width="750" height="368" alt="image" src="https://github.com/user-attachments/assets/b61db470-23f0-49a5-a05e-bb2bf4ba7d02" />  
  
<img width="758" height="360" alt="image" src="https://github.com/user-attachments/assets/769f9ac3-0e1b-490c-9b10-ea22aff32c98" />





 


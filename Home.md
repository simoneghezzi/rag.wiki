[Back to the RAG repo](https://github.com/simoneghezzi/rag)  
  
#### Notes from courses:
- [Retrieval Augmented Generation (RAG)](https://github.com/simoneghezzi/rag/wiki/RAG), by Zain Hasan - Deeplearning.ai  
- [Document AI: From OCR to Agentic Doc Extraction](https://github.com/simoneghezzi/rag/wiki/Parsing), by LandingAI - Deeplearning.ai

#### Philosophy and architecture:  
The goal is to perform an almost SOTA digitalization of small and large text content.  
The architecture is as follows:  
- The input is normally some PDF; if it's scanned from a paper book, it is a searchable pdf with 300dpi or more, good contrast, straight text, and reduced transparency of the background. 
- The PDF is then sent through simple OCR, or a VLM or other layout aware tools if images, columns, tables, graphs etc. are present.
- 4 outputs:   
  - *Markdown:* one Markdown document for people and LLMs, with images and charts plus the alt text with the VLM interpretation, and also with HTML tags for document page number, pdf page number, and chunk id if present.   
  - *HTML:* since many users cannot read Markdown files unless they have the right software, we do also an HTML version that can be opened in every browser, based on the markdown file.   
  - *JSON:* a JSON file is created with chunking, bounding boxes, etc., so that the text can be searched by a RAG even if it's large  
  - *Knowledge graph:* keeps track of connections among elements of the text, i.e. legend for a chart, but also among different documents. For now, we start with simple Python code, and when the knowledge graphs are more difficult, we will implement Neo4j or something else.  

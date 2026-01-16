from langchain_text_splitters import CharacterTextSplitter

text = """Teachers and coaches implicitly told us the returns were linear. "You get out," I heard a thousand times, "what you put in." They meant well, but this is rarely true. If your product is only half as good as your competitor's, you don't get half as many customers. You get no customers, and you go out of business.

It's obviously true that the returns for performance are superlinear in business. Some think this is a flaw of capitalism, and that if we changed the rules it would stop being true. But superlinear returns for performance are a feature of the world, not an artifact of rules we've invented. We see the same pattern in fame, power, military victories, knowledge, and even benefit to humanity. In all of these, the rich get richer."""

spliter = CharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=40,
    separator=''
)

result = spliter.split_text(text)

a = len(result)

for i in range(a):
    print("\n")
    print(result[i])
    print("\n")

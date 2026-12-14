from dotenv import load_dotenv
load_dotenv()

from langchain_google_genai import ChatGoogleGenerativeAI

model = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite")
print("___Welcome to the Chatbot for exit press 0_____")
messsages=[]
while True:
    prompt=input("YOU:")
    messsages.append(prompt)
    if prompt== "0":
        print("\n Thank you for using my chatbot !!! \n")
        break
    response = model.invoke(messsages)
    messsages.append(response.text)

    print("BOT:",response.text)
    print(messsages)

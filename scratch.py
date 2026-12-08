import os
import re
from dotenv import load_dotenv
from groq import Groq
from slack_bolt import App
from slack_bolt.adapter.socket_mode import SocketModeHandler

load_dotenv()


app = App(token=os.environ["SLACK_BOT_TOKEN"])
llm = Groq(api_key=os.environ["GROQ_API_KEY"])
MODEL = os.environ["MODEL"]

MAX_MESSAGES = 10
SYSTEM_PROMPT = "You are a helpful AI assistant in Slack. Keep answers clear and concise."

conversations = {}

@app.event("app_mention")
def handle_mention(event, say):

    thread_id = event.get("thread_ts") or event["ts"]
    raw_text = event.get("text", "")
    clean_text = re.sub(r"<@[A-Z0-9]+>", "", raw_text).strip()

    if not clean_text:
        return say(text = "Ask me something after mentioning me!")
    history = conversations.setdefault(thread_id, [])
    messages_to_send=[{"role" : "system", "content": SYSTEM_PROMPT}]+ history[-MAX_MESSAGES:] + [{"role" : "user", "content": clean_text}] 


    try:
        result = llm.chat.completions.create(
            model = MODEL,
            messages = messages_to_send
        )
        reply = result.choices[0].message.content
        prompt_tokens = result.usage.prompt_tokens
        print(f"Prompt tokens: {prompt_tokens}")


        conversations[thread_id].extend([
            {"role": "user", "content" : clean_text},
            {"role": "assistant", "content" : reply}
        ])
        conversations[thread_id] = conversations[thread_id][-MAX_MESSAGES:]
    except Exception as e:
        print(f"Error occurred: {e}")
        say(text="Sorry, I encountered an error while processing your request. Please try again later.", thread_ts=thread_id)
        return




    say(text=reply, thread_ts=thread_id)


if __name__ == "__main__":
    SocketModeHandler(app, os.environ["SLACK_APP_TOKEN"]).start()
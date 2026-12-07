from string import Template
from typing import TypedDict, Union

class TextChatMessage(TypedDict):
    role: str
    content: Union[str, Template]

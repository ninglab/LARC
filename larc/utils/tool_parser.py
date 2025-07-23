import lark

action_grammar = r"""
action: "Action: " action_name "(" action_inputs ")"
"""
code_grammar = r"""
code: "```" newline* code_block newline* "```"
code_block: action newline* code_block | comment newline* code_block | action | comment
comment: "#" /[^\n\r]+?/* newline
"""
grammar_base = r"""
WS: /[ \t\f]+/
newline: "\n" | "\r" "\n"?
%ignore WS
action: action_name "(" (newline|comment)* action_inputs (comment|newline)* ")" (newline|comment)*
action_name: /[a-zA-Z_0-9]+/
action_inputs: (action_input "," (comment|newline)*)* action_input
action_input: quoted_string | unquoted_string
quoted_string: dblquote /([^"](\\\")*)+/ dblquote | sglquote /([^'](\\\')*)+/ sglquote | bquote /([^`](\\\`)*)+/ bquote
unquoted_string: /[^,)"'`]+/
dblquote: "\""
sglquote: "'"
bquote: "`"
escape: "\\"
"""

class ToolParser(object):
    def __init__(self, available_tools, action=False, code=True):
        self.available_tools = available_tools
        starter = []
        self.grammar = grammar_base
        if action:
            starter.append("action")
            self.grammar += action_grammar
        if code:
            starter.append("code")
            self.grammar += "\n"+code_grammar
        self.grammar = "start: "+" | ".join(starter) + "\n" + self.grammar
    
    def parser_setup(self):
        self.parser = lark.Lark(self.grammar)
    
    def parse(self, text):
        return self.parser.parse(text)
    
    def execute(self, agent, text):
        results = "## Results"
        tree = self.parser.parse(text)
        acts = tree.find_data("action")
        for a in acts:
            action = a.children[0].children[-1]
            tree_inputs = next(a.find_data("action_inputs")).children
            inputs = []
            for input in tree_inputs:
                if input.data == "action_input":
                    if input.children[0].data == "quoted_string":
                        inputs.append(input.children[0].children[1].value.replace("\\\"", "\"").replace("\\'", "'").replace("\\`", "`"))
                    elif input.children[0].data == "unquoted_string":
                        inputs.append(input.children[0].children[0].value.strip())
            inputstr = ", ".join(inputs)
            results += f"""\n### Action: {action}; Inputs: {inputstr}\n"""
            if agent is not None:
                agent.tool_log.append({
                    "tool": action,
                    "args": inputs
                })
            results += str(self.available_tools[action](agent, *inputs)) + "\n"
        return results
        
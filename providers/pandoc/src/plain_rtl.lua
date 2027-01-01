-- Word marks each stretch of Urdu, Arabic or Hebrew as right to left. Markdown readers see that from the
-- letters themselves, so the marks would only bury the text in HTML tags.

function Span(span)
  if span.attributes.dir and #span.classes == 0 and span.identifier == "" then
    span.attributes.dir = nil
    if #span.attributes == 0 then return span.content end
    return span
  end
end

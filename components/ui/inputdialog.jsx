import React, { useState } from "react";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Button } from "@/components/ui/button";

export default function InputDialog({defaultURL, open, setOpen, submitCallback}) {
  const [url, setURL] = useState(defaultURL); 

  return (
    <Dialog open={open} onOpenChange={setOpen}>
      <DialogContent className="w-[calc(100%-2rem)] max-w-md rounded-lg">
        <DialogHeader>
          <DialogTitle>Enter Image URL</DialogTitle>
          <DialogDescription>
            Please provide a URL for the image you want to process
          </DialogDescription>
        </DialogHeader>
        <Input
          type="url"
          inputMode="url"
          value={url}
          onChange={(e) => setURL(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && url.trim()) {
              submitCallback(url.trim());
              setOpen(false);
            }
          }}
          placeholder="https://example.com/image.jpg"
        />
        <DialogFooter className="gap-2 sm:gap-0">
          <Button variant="outline" onClick={() => setOpen(false)}>
            Cancel
          </Button>
          <Button onClick={() => { submitCallback(url.trim()); setOpen(false); }}>
            Load Image
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}